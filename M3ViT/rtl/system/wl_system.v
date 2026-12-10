// ============================================================================
//  wl_system.v -- PS/PL system wrapper around wl_accel_core: weight-stream
//  front-end, const/control stream dispatcher, constant stores, result
//  reader and CSR decode.
//
//  Constant stores:
//    - lcon: 18-bit scalar constants, 32 slots per page. Pages 0..11 are
//      the encoder layers (per-layer zero-points, Shiftmax cz, two residual
//      constant sets); pages 12 / 13 are FRONT / BACK.
//    - LN gamma is 18 bits and signed (ViT-B gamma_q reaches 77,049).
//    - PTF alpha stores: ln1/ln2 alpha (2b/channel) read at ln_st_beat
//      AND ln_beat (stats and apply passes differ). Residual alphas are
//      DERIVED (res1 = {ln1, ln2}, res2 = {ln2, next-layer ln1}) and muxed
//      by res_which_o; blob field `an` carries the next-layer ln1 page and
//      field `ao` is ignored. Stores are double-buffered by target-layer
//      parity.
//    - eng_zp_out is a STAGE MAP, not one constant.
//
//  Control interface of the front phase (patch embedding + front residual)
//  and the back phase (final LayerNorm + classifier):
//    CSR 0x1C W/R mode {run_back[1], run_front[0]} (held across starts)
//    CSR 0x08 W wdata[0] = 1: read the classifier logits (B row 0,
//             NCLSG x 32 B) instead of the layer-11 output x
//    CSR 0x18 R {phase[9:8], cur_stage[7:4], cur_layer[3:0]}
//    s_cc type 5 (rows): header stage field [41:40] = destination
//             0 residual x, 1 region A (patch pixels, 197 x 24
//             rows), 2 region B (CLS row: 1 token x 24 rows)
//    s_cc type 0 (prm) with stage 14 / 15: patch-embed / head regions
//             (slices 216.. / 240..), boot-time, own ready counters
//    s_cc type 7: final-LN gamma/beta blob (same format as type 1/2),
//             third LN bank, boot-time, flag lnf_loaded
//    lcon page 12 (idx 384..415) = FRONT, page 13 (416..447) = BACK:
//             p12 slots 18-23 res0 {m0a,m0b,ts,zpo,zpy,zpn}, 17 zp_pe;
//             p13 slots 0,1,4,5 lnf {m0,sh,zp,zp_in}, 17 zp_head
//    alphas need no separate store: front RES
//             ao = 0 (qact_embed is per-tensor), an = layer-0 ln1 alpha;
//             final LN alpha = layer-11 `an` field (= its res2_an).
//
//  Interfaces (all @ one PL clock):
//    s_w0 / s_w1 : AXIS 128b, the two row-interleaved weight streams (the
//                  w0/w1 sections of the host image). Two 128b beats = one
//                  32 B raw-pair row; rows alternate streams (row i from
//                  stream i%2).
//                  Merge -> di8mac_pack -> packed FWFT FIFO -> ws_*.
//    s_cc        : AXIS 128b, const/control stream. Every transfer begins
//                  with a header beat  {magic 0xC0DE, type[3:0], stage[3:0],
//                  len[31:0] payload words of 8 B} in the LOW 64 bits:
//                    type 0 prm blob   (stage id selects the region)
//                    type 1 ln1 blob   type 2 ln2 blob
//                    type 3 gelu LUTs  (12 x 256 B, layer-major)
//                    type 4 exp LUT    (2048 x 4 B words, one per beat;
//                                      decoded, not used by the core)
//                    type 5 g_x rows   (197*24 x 32 B -> 2 beats/row)
//    m_y         : AXIS 128b out, result rows (CSR-commanded readout).
//    csr_*       : simple write/read register port (AXI-Lite shim in the BD).
//
//  Gates into the sequencer:
//    ws_ok      = weight FIFO holds >= WS_HEADROOM rows before a run starts
//    prm_ready  = this stage's constants region fully written this layer
//  Sticky error bits record any violation the gates cannot express
//  (ln blob late, FIFO underrun mid-run) -- observable, never silent.
// ============================================================================
`include "vit_wl_params.vh"
//  Sizes are derived from D_ATTN / D / DFF / HEADS / PE_K (prm page map, PE/head ready counts, head count,
//  pixel-row wrap). The value at the ViT-B parameters is given beside each derived constant.

module wl_system #(
  parameter BP    = `WL_B,
  parameter R     = `WL_R,
  parameter C     = `WL_C,
  parameter MTOK  = `VIT_TOKENS,
  parameter D     = `VIT_D,
  parameter DFF   = `VIT_DFF,
  parameter LANES = 32,
  parameter A_W   = `A_W,
  parameter WS_HEADROOM = 384,         // rows buffered before a run may start
  parameter D_ATTN = `VIT_D_ATTN,       // attention width (ViT-B: 768 = D)
  parameter HEADS  = `VIT_HEADS,        // attention heads (ViT-B: 12)
  parameter PE_K   = `VIT_PE_K,         // patch-embed K (768)
  parameter EH     = `VIT_EH            // expert hidden width (MoE layers)
)(
  input  wire clk,
  input  wire rst_n,

  // weight streams
  input  wire         s_w0_tvalid,  output wire s_w0_tready,
  input  wire [127:0] s_w0_tdata,
  input  wire         s_w1_tvalid,  output wire s_w1_tready,
  input  wire [127:0] s_w1_tdata,
  // const/control stream
  input  wire         s_cc_tvalid,  output wire s_cc_tready,
  input  wire [127:0] s_cc_tdata,
  input  wire         s_cc_tlast,
  // result stream
  output reg          m_y_tvalid,   input  wire m_y_tready,
  output reg  [127:0] m_y_tdata,
  output reg          m_y_tlast,
  // CSR
  input  wire         csr_we,
  input  wire [7:0]   csr_waddr,
  input  wire [31:0]  csr_wdata,
  input  wire [7:0]   csr_raddr,
  output reg  [31:0]  csr_rdata,

  // ---- K/V DRAM staging (to dma_kv: S2MM out / MM2S in) ----
  output wire         kvo_tvalid,
  input  wire         kvo_tready,
  output wire [LANES*8-1:0] kvo_tdata,
  output wire         kvo_tlast,
  input  wire         kvi_tvalid,
  output wire         kvi_tready,
  input  wire [LANES*8-1:0] kvi_tdata
);
  localparam integer DW = D/LANES;               // 24 groups per token
  // prm region table (slices of 2*BP channels): q,k,v,wo @24 each, w1 96,
  // w2 24 -> 216 slices per layer
  localparam NCLSG   = 32;    // classifier groups of 32 (1000 -> 1024)
  //  prm page map from the sizes (slices of 32 channels). ViT-B: 0/24/48/72/96/192/216/216/240/272.
  localparam [8:0] PB_K  = D_ATTN/32;          // 24
  localparam [8:0] PB_V  = 2*(D_ATTN/32);      // 48
  localparam [8:0] PB_WO = 3*(D_ATTN/32);      // 72
  localparam [8:0] PB_W1 = PB_WO + D/32;       // 96
  localparam [8:0] PB_W2 = PB_W1 + DFF/32;     // 192
  localparam [8:0] PB_LT = PB_W2 + D/32;       // 216 slices per layer
  localparam [8:0] PB_PE = PB_LT;              // 216
  localparam [8:0] PB_HD = PB_PE + D/32;       // 240
  localparam PRM_TOT = PB_HD + NCLSG;          // 272   (+ patch-embed D/32 + head 32)
  localparam integer PIX_SUBS = PE_K/LANES;    // 24 = DW at ViT-B
  localparam [1:0]   PIX_DST  = (PE_K > D) ? 2'd2 : 2'd1;   // pixel rows: region B when K > D, else A

  // ================= CSR ==================================================
  //  0x00 W start (pulse)      0x04 W merge_after
  //  0x08 W y-read command (pulse; wdata[0] = 1 selects the logits)
  //  0x0C W lcon write
  //  0x10 R status {err_ln, err_undr, busy, done}  0x14 R cycles
  //  lcon write format: wdata = {value[31:14]=18b, idx[8:0]}; idx =
  //  layer*32 + slot. Slots:
  //    0 ln1_m0  1 ln1_sh  2 ln2_m0  3 ln2_sh
  //    4 ln1_zp  5 ln1_zpin 6 ln2_zp 7 ln2_zpin
  //    8 sx_m0   9 sx_sh  10 sx_zp  11 cz[15:0]  12 cz[32:16] (17b)
  //   13 ctx_m0 14 ctx_sh 15 ctx_zp 16 zp_wo_out 17 zp_fc2_out
  //   18-23 res1 {m0a,m0b,ts,zpo,zpy,zpn}   24-29 res2 {same}
  reg        start;
  reg [3:0]  merge_after;
  reg [17:0] lcon [0:511];    // pages 12/13 = FRONT/BACK constants
  reg        run_front_r, run_back_r, yrd_b;
  //  Mixture-of-experts (MoE) control:
  //    0x20 W moe_mask[11:0]           layers run as mixture-of-experts (pause after LN2)
  //    0x24 W x_go {n[8:0]}            run one expert FFN on A rows 0..n-1 (accepted once its 18 prm slices
  //                                    and its GELU LUT (type 3, stage 1) landed since the pause began)
  //    0x28 W x_resume                 continue at RES2 (A = combined MoE rows)
  //    0x08 W {n[24:16], a[1], b[0]}   y readout: b = logits, a = region A, n = token count (0 = all)
  //    0x10 R bit 4 = x_pause          0x2C R {x_active[8], xlut_ok[7], xprm_cnt[5:0]}
  reg        yrd_a;
  reg [8:0]  yrd_n;
  reg [11:0] moe_mask_r;
  reg        x_req, x_res_req;
  reg [8:0]  x_req_n;
  wire       x_take, x_res_take;
  wire       x_pause_w;
  reg        x_active, xlut_ok;
  reg [5:0]  xprm_cnt;
  wire [1:0] phase;
  reg        yrd_go;
  reg [31:0] cycles;
  wire busy, done;
  //  declared here (not at their driving sections below): the 0x18 CSR read
  //  references them, and xvlog/VRFC enforces declaration-before-use
  wire [3:0] cur_layer;
  wire [3:0] cur_stage;
  reg  done_seen, err_undr, err_ln;
  always @(posedge clk) begin
    if (!rst_n) begin
      start <= 0; merge_after <= 4'd15; yrd_go <= 0; cycles <= 0;
      done_seen <= 0; run_front_r <= 0; run_back_r <= 0; yrd_b <= 0;
      yrd_a <= 0; yrd_n <= MTOK[8:0]; moe_mask_r <= 0; x_req <= 0; x_res_req <= 0; x_req_n <= 0;
    end else begin
      start <= 0; yrd_go <= 0;
      if (x_take)     x_req     <= 0;      // requests are consumed by the MoE gate below
      if (x_res_take) x_res_req <= 0;
      if (csr_we) case (csr_waddr)
        8'h00: start <= 1;
        8'h04: merge_after <= csr_wdata[3:0];
        8'h08: begin yrd_go <= 1; yrd_b <= csr_wdata[0]; yrd_a <= csr_wdata[1];
                     yrd_n <= (csr_wdata[24:16] == 9'd0) ? MTOK[8:0] : csr_wdata[24:16]; end
        8'h20: moe_mask_r <= csr_wdata[11:0];
        8'h24: begin x_req <= 1; x_req_n <= csr_wdata[8:0]; end
        8'h28: x_res_req <= 1;
        8'h0C: lcon[csr_wdata[8:0]] <= csr_wdata[31:14];
        8'h1C: begin run_front_r <= csr_wdata[0]; run_back_r <= csr_wdata[1]; end
        default: ;
      endcase
      if (start) begin cycles <= 0; done_seen <= 0; end
      else if (busy) cycles <= cycles + 1;
      if (done) done_seen <= 1;
    end
  end
  always @* case (csr_raddr)
    8'h10:   csr_rdata = {27'd0, x_pause_w, err_ln, err_undr, busy, done_seen};   // bit 4 = x_pause
    8'h2C:   csr_rdata = {23'd0, x_active, xlut_ok, 1'b0, xprm_cnt};
    8'h14:   csr_rdata = cycles;
    //  0x18: sequencer position, read-only. The blob-delivery protocol needs
    //  the PS to see {phase, cur_stage, cur_layer}: the host application
    //  polls this register and sends layer li's bundle once layer li-1 has
    //  reached stage 12 (FC2).
    8'h18:   csr_rdata = {22'd0, phase, cur_stage, cur_layer};
    8'h1C:   csr_rdata = {30'd0, run_back_r, run_front_r};
    default: csr_rdata = 32'hC0DE0001;
  endcase

  // ================= weight front-end =====================================
  //  per-stream: 2 beats -> one 256b row; then strict alternation merge.
  reg  [127:0] w0_half, w1_half;
  reg          w0_have, w1_have, w_turn;      // turn: 0 -> next row from s0
  wire [255:0] w0_row = {s_w0_tdata, w0_half};
  wire [255:0] w1_row = {s_w1_tdata, w1_half};
  //  row is complete when the second beat is offered; consume respects turn
  wire w0_rdy = w0_have & s_w0_tvalid;
  wire w1_rdy = w1_have & s_w1_tvalid;
  wire        mrg_valid = w_turn ? w1_rdy : w0_rdy;
  wire [255:0] mrg_row  = w_turn ? w1_row : w0_row;
  //  di8mac_pack accepts 1 row/cycle; FIFO backpressure via count
  localparam WFD = 512;
  //  max_fanout: the two pointers address every memory primitive of wf_mem
  //  (432b x 512). A pointer is a NARROW CONTROL net, which is the case where
  //  register replication helps timing (on wide data buses it costs).
  (* max_fanout = 32 *) reg [9:0] wf_wp, wf_rp;
  wire [9:0] wf_cnt = wf_wp - wf_rp;
  wire       wf_room = (wf_cnt < WFD - 8);
  wire       mrg_take = mrg_valid & wf_room;
  assign s_w0_tready = wf_room & (~w0_have | (~w_turn & w0_have));
  assign s_w1_tready = wf_room & (~w1_have | ( w_turn & w1_have));
  always @(posedge clk) begin
    if (!rst_n) begin w0_have <= 0; w1_have <= 0; w_turn <= 0; end
    else begin
      if (s_w0_tvalid & s_w0_tready) begin
        if (!w0_have) begin w0_half <= s_w0_tdata; w0_have <= 1; end
        else if (~w_turn & mrg_take) w0_have <= 0;          // row consumed
      end else if (~w_turn & mrg_take) w0_have <= 0;
      if (s_w1_tvalid & s_w1_tready) begin
        if (!w1_have) begin w1_half <= s_w1_tdata; w1_have <= 1; end
        else if (w_turn & mrg_take) w1_have <= 0;
      end else if (w_turn & mrg_take) w1_have <= 0;
      if (mrg_take) w_turn <= ~w_turn;
    end
  end

  //  pack the merged raw row (16 pairs) -> A+SF, then FIFO the packed rows
  wire              pk_v;
  wire [BP*A_W-1:0] pk_a;
  wire [BP-1:0]     pk_sf;
  di8mac_pack #(.BP(BP), .A_W(A_W)) u_pack (
    .clk(clk), .rst_n(rst_n),
    .in_valid(mrg_take), .w_pairs(mrg_row),
    .out_valid(pk_v), .a_row(pk_a), .sf_row(pk_sf)
  );
  //  The weight FIFO maps to BLOCK RAM (6 x RAMB36, 512 x 72): plain write
  //  port, synchronous read at the NEXT read pointer into wf_mq, and the
  //  same-cycle write->read bypass as a registered select AFTER the memory.
  //  wf_front therefore always shows the row at wf_rp (first-word
  //  fall-through).
  (* ram_style = "block" *) reg [BP*A_W+BP-1:0] wf_mem [0:WFD-1];
  reg [BP*A_W+BP-1:0] wf_mq, wf_byp_d;
  reg                 wf_byp_q;
  wire [BP*A_W+BP-1:0] wf_front = wf_byp_q ? wf_byp_d : wf_mq;
  wire ws_pop;
  wire wf_empty = (wf_cnt == 0);
  wire wf_pop   = ws_pop & ~wf_empty;
  wire [9:0] wf_rp_nxt = wf_rp + wf_pop;
  always @(posedge clk) begin
    if (pk_v && rst_n) wf_mem[wf_wp[8:0]] <= {pk_a, pk_sf};
    wf_mq    <= wf_mem[wf_rp_nxt[8:0]];
    wf_byp_q <= pk_v && (wf_wp[8:0] == wf_rp_nxt[8:0]);
    wf_byp_d <= {pk_a, pk_sf};
  end
  always @(posedge clk) begin
    if (!rst_n) begin wf_wp <= 0; wf_rp <= 0; end
    else begin
      if (pk_v) wf_wp <= wf_wp+1;
      wf_rp <= wf_rp_nxt;
    end
  end
  wire ws_valid = ~wf_empty;
  wire ws_ok    = (wf_cnt >= WS_HEADROOM);
  //  underrun = engine popped while empty during a projection run: sticky
  //  (cur_stage declared up at the CSR block: 0x18 reads it)
  always @(posedge clk)
    if (!rst_n) err_undr <= 0;
    else if (ws_pop & wf_empty) err_undr <= 1;

  // ================= const/control dispatcher =============================
  localparam CC_IDLE=0, CC_PRM=1, CC_LN=2, CC_GLUT=3, CC_ELUT=4, CC_GX=5,
             CC_ALP=6;   // PTF alpha tables
  reg [2:0]  cc_st;
  reg [31:0] cc_len;                       // payload words (8 B) remaining
  reg [3:0]  cc_stage;
  reg        cc_ln2;
  reg        cc_lnf;                       // type 7 final-LN blob
  reg  [1:0] gx_dst;                       // type 5 destination
  reg  [4:0] prm_pe_done;                  // boot-time regions,
  reg  [5:0] prm_hd_done;                  //     never swapped per layer
  reg        lnf_loaded;
  //  blobs carry a TARGET LAYER tag (header [39:36]): the PS streams layer
  //  li+1's blobs while li still runs (after li's FC2 dispatch — all of
  //  li's constants consumed by then). Counters are kept as
  //  current/staged pairs swapped at the layer flip. The blobs cannot be
  //  delivered at the flip itself: LN1 starts 2 cycles into the new layer.
  reg [3:0]  cc_tgt;
  reg [8:0]  prm_slices_stg;
  reg [1:0]  ln_loaded_stg;
  assign s_cc_tready = 1'b1;               // sinks are always writable
  wire cc_beat = s_cc_tvalid;              // 2 words per 128b beat

  //  prm region store: PRM_TOT slices x {m0,sh,bias}x32ch, in 16 block-RAM
  //  banks (one per channel PAIR): each blob beat writes ONE whole 108b word
  //  to bank prm_wch/2; the read fetches all 16 banks at prm_slice in
  //  parallel, SYNC (1 cycle) -- wl_accel_core delays the engine-side prm
  //  write strobe by one stage to match (prm_we_d pipe).
  //  word layout per bank: {bias_odd, bias_even, sh_odd, sh_even, m0_odd,
  //  m0_even} = 64+12+32 = 108 bits.
  //  The 16 bank arrays live in the G_PRMB generate below (a single flat
  //  array with 16 parallel readers does not infer as RAM). The write side
  //  broadcasts one 108b word + bank select; each bank decodes its own hit.
  reg         prm_wr_en;
  reg [3:0]   prm_wr_bank;
  reg [8:0]   prm_wr_addr;
  reg [107:0] prm_wr_word;
  reg [8:0]  prm_wslice;                   // slice being assembled
  reg [4:0]  prm_wch;                      // channel within slice (steps 2)
  reg [8:0]  prm_slices_done;
  //  stage -> region base/size (slices)
  function [8:0] prm_base; input [3:0] s; case (s)
    4'd1: prm_base = 9'd0;    4'd2: prm_base = PB_K;
    4'd3: prm_base = PB_V;    4'd7: prm_base = PB_WO;
    4'd10: prm_base = PB_W1;
    4'd14: prm_base = PB_PE;  4'd15: prm_base = PB_HD;      // PE / head
    default: prm_base = PB_W2;                              // FC2
  endcase endfunction
  function [8:0] prm_need; input [3:0] s; case (s)
    //  need = TOTAL slices landed before the stage may start. Blobs arrive
    //  in region order (q,k,v,wo,w1,w2), so K needs q+k = 48 and V needs 72.
    4'd1: prm_need = PB_K;
    4'd2: prm_need = PB_V;
    4'd3: prm_need = PB_WO;
    4'd7:  prm_need = PB_W1;                                 // through wo end
    4'd10: prm_need = PB_W2;                                 // through w1 end
    4'd12: prm_need = PB_LT;
    default: prm_need = 9'd0;
  endcase endfunction

  //  ln store: {bank, beat} -> 32x{beta,gamma}; written 2 channels/beat.
  //  Addressed as a CONCATENATION {bank, beat[4:0]}, so bank 1 occupies
  //  32..32+DW-1 — every bank spans 32 rows, not DW (=24).
  //  BANKED per lane: 32 narrow lane banks of 50b {beta, gamma} rows -- the
  //  same generate pattern the prm store uses, which infers cleanly (one
  //  wide, shallow array does not). Two lane banks written per blob beat.
  reg         lnw_wr_en;
  reg [4:0]   lnw_wr_lane;                 // even lane of the pair
  reg [6:0]   lnw_wr_addr;                 // {bank[1:0], beat}; bank 2 = final LN
  reg [99:0]  lnw_wr_word;   // {beta_o[32], gamma_o[18], beta_e, gamma_e}
                             //  gamma is 18b and signed: ViT-B gamma_q
                             //  reaches 77,049.
  reg [5:0] ln_wbeat;
  reg [4:0] ln_wch;
  reg [1:0] ln_loaded;                     // ln1/ln2 blob landed this layer

  //  PTF alpha tables (declared here with the other loader state: the cc
  //  reset block below references alp_waddr/alp_loaded and xvlog/VRFC
  //  enforces declaration-before-use).
  //  PER-LANE banks, NOT flat 768-entry arrays. A flat table read by all
  //  32 lanes at once is a 32-read-port memory, which Vivado cannot build:
  //  it becomes registers and mux trees.
  //  Each lane owns 2b tables of 32 entries per page (D/LANES = 24 beats
  //  used), and the LN stats/apply passes get SEPARATE copies because they
  //  read at different indices in the same cycle.
  reg [9:0]   alp_waddr;
  reg         alp_loaded;
  reg         alp_we;
  //  One registered write bundle: enable, data, address and page are
  //  captured together, the discipline CC_PRM/CC_LN use.
  reg [127:0] alp_wdata;
  reg [5:0]   alp_wsel;                    // {beat[4:0], half} being written
  reg         alp_wpage;                   // target-layer parity (dbl buffer)

  //  gelu LUT store, 12 x 256 bytes.
  //  ROW-WIDE (128b) staging store, not 3,072 bytes. The loader writes 16
  //  bytes per beat: one 128b row per beat is a single write port (a byte
  //  array would need 16 simultaneous write ports, which no RAM provides),
  //  and the read is a 16:1 byte select. Kept in distributed RAM.
  (* ram_style = "distributed" *) reg [127:0] glut [0:255];  // 12 x 16 rows
  reg [11:0] gl_waddr;
  reg        glut_loaded;
  reg        cc_xlut;                      // type 3 stage 1 = one expert LUT -> glut page 12
  reg        x_pause_q;
  reg [11:0] el_waddr;
  //  g_x loader
  reg [8:0]  gx_tok;  reg [5:0] gx_sub;  reg gx_half;
  reg [127:0] gx_lo;
  //  (cur_layer declared up at the CSR block: 0x18 reads it)
  reg  [3:0] last_layer_q;

  integer ci;
  always @(posedge clk) begin
    if (!rst_n) begin
      cc_st <= CC_IDLE; cc_len <= 0; prm_wslice <= 0; prm_wch <= 0;
      prm_wr_en <= 1'b0; lnw_wr_en <= 1'b0;
      prm_slices_done <= 0; ln_wbeat <= 0; ln_wch <= 0; ln_loaded <= 0;
      gl_waddr <= 0; el_waddr <= 0; gx_tok <= 0; gx_sub <= 0; gx_half <= 0;
      glut_loaded <= 0; cc_stage <= 0; cc_ln2 <= 0; last_layer_q <= 4'hF;
      alp_waddr <= 0; alp_loaded <= 0; alp_we <= 1'b0;
      alp_wdata <= 0; alp_wsel <= 0; alp_wpage <= 0;
      cc_tgt <= 0; prm_slices_stg <= 0; ln_loaded_stg <= 0;
      cc_lnf <= 0; gx_dst <= 0; prm_pe_done <= 0; prm_hd_done <= 0;
      lnf_loaded <= 0;
      cc_xlut <= 0; x_pause_q <= 0; xlut_ok <= 0; xprm_cnt <= 0;
    end else begin
      //  a new MoE pause starts an empty expert-constant account
      x_pause_q <= x_pause_w;
      if (x_pause_w && !x_pause_q) begin xlut_ok <= 1'b0; xprm_cnt <= 6'd0; end
      prm_wr_en <= 1'b0;                       // banked-write pulse default
      alp_we    <= 1'b0;
      lnw_wr_en <= 1'b0;
      //  layer boundary: staged (next-layer) counters become current. The
      //  BOOT transition (reset sentinel F -> layer 0) must NOT swap:
      //  layer 0's blobs are loaded pre-start into the CURRENT counters.
      if (cur_layer != last_layer_q) begin
        last_layer_q <= cur_layer;
        if (last_layer_q != 4'hF) begin
          prm_slices_done <= prm_slices_stg;
          ln_loaded       <= ln_loaded_stg;
          prm_slices_stg  <= 0;
          ln_loaded_stg   <= 0;
        end
      end
      if (cc_beat) begin
      case (cc_st)
        CC_IDLE: if (s_cc_tdata[63:48] == 16'hC0DE) begin
          cc_len   <= s_cc_tdata[31:0];
          cc_stage <= s_cc_tdata[43:40];
          cc_tgt   <= s_cc_tdata[39:36];
          case (s_cc_tdata[47:44])
            4'd0: begin cc_st <= CC_PRM;
                        prm_wslice <= prm_base(s_cc_tdata[43:40]);
                        prm_wch <= 0; end
            4'd1: begin cc_st <= CC_LN;  cc_ln2 <= 0; cc_lnf <= 0; ln_wbeat <= 0; ln_wch <= 0; end
            4'd2: begin cc_st <= CC_LN;  cc_ln2 <= 1; cc_lnf <= 0; ln_wbeat <= 0; ln_wch <= 0; end
            4'd7: begin cc_st <= CC_LN;  cc_ln2 <= 0; cc_lnf <= 1; ln_wbeat <= 0; ln_wch <= 0; end
            4'd3: begin cc_st <= CC_GLUT; cc_xlut <= (s_cc_tdata[43:40] != 4'd0);
                        gl_waddr <= (s_cc_tdata[43:40] != 4'd0) ? 12'hC00 : 12'd0; end   // expert LUT: page 12
            4'd4: begin cc_st <= CC_ELUT; el_waddr <= 0; end
            4'd5: begin cc_st <= CC_GX;  gx_tok <= 0; gx_sub <= 0; gx_half <= 0;
                        gx_dst <= s_cc_tdata[41:40]; end
            //  type 6: PTF alpha tables. One BYTE per channel,
            //  {an, ao, ln2, ln1} 2 bits each -> 16 channels
            //  per 128b beat. Per-layer, resent like the ln blobs.
            //  Field an = NEXT layer's ln1 alpha (res2_an
            //  semantics); field ao is IGNORED (res ao derives from
            //  ln1/ln2). Written to page cc_tgt[0] (double buffer).
            4'd6: begin cc_st <= CC_ALP; alp_waddr <= 0; end
            default: cc_st <= CC_IDLE;
          endcase
        end
        //  payload: 2 words of 8 B per beat, low word first
        CC_PRM: begin : PRMW
          reg [63:0] wlo, whi;
          begin
            wlo = s_cc_tdata[63:0]; whi = s_cc_tdata[127:64];
            prm_wr_en   <= 1'b1;
            prm_wr_bank <= prm_wch[4:1];
            prm_wr_addr <= prm_wslice;
            prm_wr_word <= {whi[63:32], wlo[63:32],   // bias odd, even
                            whi[21:16], wlo[21:16],   // sh   odd, even
                            whi[15:0],  wlo[15:0]};   // m0   odd, even
            if (prm_wch == 5'd30) begin
              prm_wch <= 0; prm_wslice <= prm_wslice + 1;
              if      (cc_stage == 4'd14)  prm_pe_done <= prm_pe_done + 1;
              else if (cc_stage == 4'd15)  prm_hd_done <= prm_hd_done + 1;
              else if (cc_tgt == cur_layer) prm_slices_done <= prm_slices_done + 1;
              else                     prm_slices_stg  <= prm_slices_stg + 1;
              //  expert FC1 / FC2 constants delivered during an MoE pause
              if (x_pause_w && (cc_stage == 4'd10 || cc_stage == 4'd12) && xprm_cnt != 6'h3F)
                xprm_cnt <= xprm_cnt + 1;
            end else prm_wch <= prm_wch + 2;
            cc_len <= cc_len - 2;
            if (cc_len <= 2) cc_st <= CC_IDLE;
          end
        end
        CC_LN: begin : LNW
          reg [63:0] wlo, whi;
          begin
            wlo = s_cc_tdata[63:0]; whi = s_cc_tdata[127:64];
            lnw_wr_en   <= 1'b1;
            lnw_wr_lane <= ln_wch;
            lnw_wr_addr <= {cc_lnf, cc_ln2, ln_wbeat[4:0]};
            lnw_wr_word <= {whi[63:32], whi[17:0],   // odd:  beta, gamma18
                            wlo[63:32], wlo[17:0]};  // even: beta, gamma18
            if (ln_wch == 5'd30) begin
              ln_wch <= 0; ln_wbeat <= ln_wbeat + 1;
            end else ln_wch <= ln_wch + 2;
            cc_len <= cc_len - 2;
            if (cc_len <= 2) begin
              cc_st <= CC_IDLE;
              if (cc_lnf)                   lnf_loaded            <= 1'b1;
              else if (cc_tgt == cur_layer) ln_loaded[cc_ln2]     <= 1'b1;
              else                     ln_loaded_stg[cc_ln2] <= 1'b1;
            end
          end
        end
        CC_GLUT: begin : GLW2
          begin
            glut[gl_waddr[11:4]] <= s_cc_tdata;      // one row per beat
            gl_waddr <= gl_waddr + 16;
            cc_len <= cc_len - 2;
            if (cc_len <= 2) begin cc_st <= CC_IDLE;
              if (cc_xlut) xlut_ok <= 1'b1; else glut_loaded <= 1;   // expert LUT | layer LUTs
            end
          end
        end
        CC_ALP: begin : ALPW
          begin
            alp_we    <= 1'b1;           // enable, data, address and
            alp_wdata <= s_cc_tdata;     // page are captured together
            alp_wsel  <= alp_waddr[9:4];
            alp_wpage <= cc_tgt[0];
            alp_waddr <= alp_waddr + 16;
            cc_len <= cc_len - 2;
            if (cc_len <= 2) begin cc_st <= CC_IDLE; alp_loaded <= 1; end
          end
        end
        CC_ELUT: begin
          //  boot-only: ONE 32b LUT word per beat (low 32 bits), len still
          //  counts 8 B payload words (2 per beat) -- the PS packs one exp
          //  word per beat for simplicity
          el_waddr <= el_waddr + 1;
          cc_len   <= cc_len - 2;
          if (cc_len <= 2) cc_st <= CC_IDLE;
        end
        //  len counts 8 B words = 2 per BEAT -- decrement on EVERY beat
        //  (one row takes two beats).
        CC_GX: begin
          if (!gx_half) begin gx_lo <= s_cc_tdata; gx_half <= 1; end
          else begin
            gx_half <= 0;
            if (gx_sub + 1 == ((gx_dst == PIX_DST) ? PIX_SUBS : DW)) begin gx_sub <= 0; gx_tok <= gx_tok + 1; end   // pixel rows are PE_K/32 subs
            else gx_sub <= gx_sub + 1;
          end
          cc_len <= cc_len - 2;
          if (cc_len <= 2) cc_st <= CC_IDLE;
        end
        default: cc_st <= CC_IDLE;
      endcase
      end
    end
  end

  wire prm_ready = x_active ? 1'b1 :                                  // expert run (gated at x_go)
                   (cur_stage == 4'd14) ? (prm_pe_done >= D/32) :     // 24 at ViT-B
                   (cur_stage == 4'd15) ? (prm_hd_done >= NCLSG) :    // 32
                   (prm_slices_done >= prm_need(cur_stage));
  //  sticky: an LN pass started before its blob landed
  wire ln_go_obs, ln_sel_obs;
  //  declared here, not at the alpha store below: the constant
  //  fan-out references them and xvlog/VRFC enforces
  //  declaration-before-use.
  wire res_which_obs;
  wire [5:0] ln_st_beat_w, res_beat_w;
  always @(posedge clk)
    if (!rst_n) err_ln <= 0;
    else if (ln_go_obs && (phase == 2'd2 ? !lnf_loaded : !ln_loaded[ln_sel_obs]))
      err_ln <= 1;

  //  gelu LUT replay: at start (layer 0) and on every layer change
  reg  [8:0] gr_cnt;
  reg        gr_run;
  //  x_go is accepted when the expert's constants landed; its LUT (glut page 12) is then replayed into
  //  the fused GELU tables and only after that the sequencer gets its x_go pulse
  localparam integer XPRM_NEED = EH/32 + D/32;       // FC1 + FC2 slices of one expert (12 + 6)
  reg        gr_x, x_rep, seq_x_go, seq_x_resume;
  assign x_take     = x_req && x_pause_w && !x_rep && !gr_run && xlut_ok && (xprm_cnt >= XPRM_NEED);
  assign x_res_take = x_res_req && x_pause_w && !x_rep && !x_req;
  reg        gl_lut_we;
  reg [7:0]  gl_lut_addr;
  reg [127:0] gl_row;
  reg [3:0]  gl_sel;
  wire [7:0] gl_lut_data = gl_row[gl_sel*8 +: 8];
  always @(posedge clk) begin
    if (!rst_n) begin gr_cnt <= 0; gr_run <= 0; gl_lut_we <= 0;
      gr_x <= 0; x_rep <= 0; seq_x_go <= 0; seq_x_resume <= 0; x_active <= 0; end
    else begin
      gl_lut_we <= 0; seq_x_go <= 0; seq_x_resume <= 0;
      if (x_rep && !gr_run) begin                  // expert LUT in place -> run the expert
        x_rep <= 0; seq_x_go <= 1; x_active <= 1;
      end
      if (x_res_take) begin seq_x_resume <= 1; x_active <= 0; end
      if ((start && glut_loaded) || (cur_layer != last_layer_q)) begin
        gr_run <= 1; gr_cnt <= 0; gr_x <= 0;
      end else if (x_take) begin
        gr_run <= 1; gr_cnt <= 0; gr_x <= 1; x_rep <= 1;
      end else if (gr_run) begin
        gl_lut_we   <= 1;
        //  ^0x80: wl_accel_core looks up lut[code ^ 0x80] (its GELU
        //  capture flips the MSB to index a signed-ordered table). Table
        //  byte gr_cnt is therefore written to address gr_cnt^0x80, and
        //  the host ships gelu_tab.memh in plain code order.
        gl_lut_addr <= gr_cnt[7:0] ^ 8'h80;
        gl_row      <= glut[{(gr_x ? 4'd12 : cur_layer), gr_cnt[7:4]}];   // expert page 12
        gl_sel      <= gr_cnt[3:0];
        if (gr_cnt == 9'd255) gr_run <= 0;
        else gr_cnt <= gr_cnt + 1;
      end
    end
  end
  //  exp LUT write bundle, decoded from the CC stream (type 4, boot only):
  //  ONE 32b word per beat, taken from the LOW payload word. The core's
  //  sx_lut port is tied off at the u_seq instance below.
  wire        sx_lut_we   = cc_beat && (cc_st == CC_ELUT);
  wire [10:0] sx_lut_addr = el_waddr[10:0];
  wire [31:0] sx_lut_data = s_cc_tdata[31:0];

  // ================= result reader ========================================
  localparam YR_IDLE=0, YR_REQ=1, YR_D1=2, YR_D2=3, YR_LO=4, YR_HI=5;
  reg [2:0] yr_st;
  reg [8:0] yr_tok; reg [5:0] yr_sub;
  reg [LANES*8-1:0] yr_row;
  wire [LANES*8-1:0] y_row;
  always @(posedge clk) begin
    if (!rst_n) begin
      yr_st <= YR_IDLE; yr_tok <= 0; yr_sub <= 0;
      m_y_tvalid <= 0; m_y_tlast <= 0;
    end else begin
      case (yr_st)
        YR_IDLE: if (yrd_go && (!busy || x_pause_w)) begin yr_tok <= 0; yr_sub <= 0; yr_st <= YR_REQ; end   // also while paused
        //  (yrd_b = logits: token 0 only, NCLSG groups -- see YR_HI)
        YR_REQ:  yr_st <= YR_D1;                    // y_rd_en asserted this cycle
        YR_D1:   yr_st <= YR_D2;
        YR_D2:   begin yr_row <= y_row; yr_st <= YR_LO; end
        YR_LO: begin
          m_y_tvalid <= 1; m_y_tdata <= yr_row[127:0]; m_y_tlast <= 0;
          if (m_y_tvalid && m_y_tready) begin m_y_tvalid <= 0; yr_st <= YR_HI; end
        end
        YR_HI: begin
          m_y_tvalid <= 1; m_y_tdata <= yr_row[255:128];
          m_y_tlast <= yrd_b ? (yr_sub == NCLSG-1)
                             : (yr_tok == yrd_n-1) && (yr_sub == DW-1);   // token count
          if (m_y_tvalid && m_y_tready) begin
            m_y_tvalid <= 0;
            if (yrd_b) begin
              if (yr_sub + 1 == NCLSG) yr_st <= YR_IDLE;
              else begin yr_sub <= yr_sub + 1; yr_st <= YR_REQ; end
            end else if (yr_sub + 1 == DW) begin
              yr_sub <= 0;
              if (yr_tok + 1 == yrd_n) yr_st <= YR_IDLE;   // token count
              else begin yr_tok <= yr_tok + 1; yr_st <= YR_REQ; end
            end else begin yr_sub <= yr_sub + 1; yr_st <= YR_REQ; end
          end
        end
        default: yr_st <= YR_IDLE;
      endcase
    end
  end
  wire y_rd_en = (yr_st == YR_REQ);

  // ================= per-layer scalar constants ===========================
  wire [5:0]  ln_beat;
  //  ---- constant fan-out from lcon (page*32 + slot) ----
  //  REGISTERED: as combinational wires these would be 16:1 LUTRAM muxes
  //  off cur_layer landing DIRECTLY on DSP operand ports. Every constant
  //  here is quasi-static (changes once per layer / per stage), and at
  //  least 33 cycles pass between a layer flip and the first datapath beat
  //  that consumes one, so one register stage is invisible. Per-BEAT
  //  addresses (prm_addr, ln_beat, ln_st_beat, res_beat) have ZERO slack
  //  and stay combinational.
  //  Constant PAGE = layer, or 12 (FRONT) / 13 (BACK) outside the
  //  encoder phase. Registered: phase/cur_layer are quasi-static and the
  //  >= 33-cycle settle margin above covers the extra stage.
  reg  [3:0] lc_pg;
  always @(posedge clk)
    lc_pg <= (phase == 2'd0) ? 4'd12 : (phase == 2'd2) ? 4'd13 : cur_layer;
  //  The LN block takes its statistics from the residual stream and applies
  //  ~100 cycles behind it, i.e. the LN pass that FOLLOWS a residual runs
  //  DURING that residual. The LN constants therefore show the NEXT pass
  //  while a residual stage is current:
  //    front RES1 (phase 0, stage 8)  -> LN1 of layer 0 (phase 1, page 0)
  //    RES1 (phase 1, stage 8)        -> LN2 of this layer
  //    RES2 (phase 1, stage 13)       -> LN1 of layer+1, or the final LN (phase 2)
  //    LN1/LN2/HEAD stages themselves -> the current pass
  //  Only the ln_* consumer paths use this view; res_*/sx_*/ctx_* keep lc_pg.
  wire [1:0] ln_ph_n  = (phase == 2'd0 && cur_stage == 4'd8)  ? 2'd1 :
                        (phase == 2'd1 && cur_stage == 4'd13 && cur_layer == 4'd11) ? 2'd2 : phase;
  wire [3:0] ln_lay_n = (phase == 2'd1 && cur_stage == 4'd13 && cur_layer != 4'd11) ? cur_layer + 4'd1 : cur_layer;
  wire       ln_sel_n = (phase == 2'd1) && (cur_stage == 4'd8 || cur_stage == 4'd9);
  reg  [3:0] lc_pg_ln;
  always @(posedge clk)
    lc_pg_ln <= (ln_ph_n == 2'd0) ? 4'd12 : (ln_ph_n == 2'd2) ? 4'd13 : ln_lay_n;
  //  final LN reads the ln1 slot positions of page 13; front RES the res1 set
  wire ln_sel_c = ln_sel_n && (ln_ph_n != 2'd2);
  `define LCN(sl) lcon[{lc_pg_ln, 5'd``sl}]
  `define LC(sl) lcon[{lc_pg, 5'd``sl}]
  reg signed [15:0] ln_m0, ln_zp, ln_zp_in, sx_m0_c, sx_zp_c, ctx_m0;
  reg        [5:0]  ln_sh, sx_sh_c, ctx_sh;
  reg signed [63:0] smx_cz;
  reg signed [15:0] eng_zp_out;
  reg signed [17:0] res_m0a, res_m0b;
  reg        [5:0]  res_ts;
  reg signed [15:0] res_zpo, res_zpy, res_zpn;
  //  residual sets: res_which_o picks res2 (slots 24-29) else res1 (18-23)
  wire [4:0] rb = (res_which_obs && phase != 2'd0) ? 5'd24 : 5'd18;
  always @(posedge clk) begin
    ln_m0    <= ln_sel_c ? $signed(`LCN(2)[15:0]) : $signed(`LCN(0)[15:0]);   // next-pass page
    ln_sh    <= ln_sel_c ? `LCN(3)[5:0] : `LCN(1)[5:0];
    ln_zp    <= ln_sel_c ? $signed(`LCN(6)[15:0]) : $signed(`LCN(4)[15:0]);
    ln_zp_in <= ln_sel_c ? $signed(`LCN(7)[15:0]) : $signed(`LCN(5)[15:0]);
    sx_m0_c  <= $signed(`LC(8)[15:0]);
    sx_sh_c  <= `LC(9)[5:0];
    sx_zp_c  <= $signed(`LC(10)[15:0]);
    //  cz needs 33 BITS (layer-0 cz = 0x1_280BAF1F = 4.97e9). lcon slots
    //  are 18b, so two slots carry it: slot 11 = cz[15:0], slot 12 =
    //  cz[32:16] (17 bits). Zero-extend to 64: cz is positive by
    //  construction; a bare 33-bit $signed would read layer 0 as negative.
    smx_cz   <= {31'd0, `LC(12)[16:0], `LC(11)[15:0]};
    ctx_m0   <= $signed(`LC(13)[15:0]);
    ctx_sh   <= `LC(14)[5:0];
    //  eng_zp_out is a STAGE MAP: Q/K/V and FC1 capture at offset-binary
    //  128; ctx/Wo/FC2 at their own zero-points. cur_stage
    //  settles >= 2 cycles before the engine's first capture of any stage.
    eng_zp_out <= (cur_stage==4'd1 || cur_stage==4'd2 ||
                   cur_stage==4'd3 || cur_stage==4'd10) ? 16'sd128 :
                  (cur_stage==4'd6)  ? $signed(`LC(15)[15:0]) :
                  (cur_stage==4'd7)  ? $signed(`LC(16)[15:0]) :
                  (cur_stage==4'd12 || cur_stage==4'd14 ||
                   cur_stage==4'd15) ? $signed(`LC(17)[15:0]) : 16'sd0;
    res_m0a <= $signed(lcon[{lc_pg, rb        }]);
    res_m0b <= $signed(lcon[{lc_pg, rb + 5'd1 }]);
    res_ts  <=         lcon[{lc_pg, rb + 5'd2 }][5:0];
    res_zpo <= $signed(lcon[{lc_pg, rb + 5'd3 }][15:0]);
    res_zpy <= $signed(lcon[{lc_pg, rb + 5'd4 }][15:0]);
    res_zpn <= $signed(lcon[{lc_pg, rb + 5'd5 }][15:0]);
  end

  //  prm provider: banked read at region(stage) + prm_addr, plus the
  //  SV per-tensor ctx map (stage 6 uses lcon scalars)
  //  The sequencer port is $clog2(MAXBLK*C) bits (7 at ViT-B = this wire; 6 / 5 at ViT-S / ViT-Tiny).
  //  Connect a wire of the PORT width and zero-extend by assignment (no reliance on port-width coercion).
  //  The requant-constant store also holds the 1,024-class head (16 blocks at C=2), so MAXB is never below the
  //  head block count: ViT-Tiny has DFF/64/C = 12 < 16. ViT-B 48, ViT-S 24.
  localparam integer MAXB = ((DFF > 1024) ? DFF : 1024)/(2*BP*C);
  localparam integer PAW = $clog2(MAXB*C);
  wire [PAW-1:0] prm_addr_n;
  wire [6:0] prm_addr_obs = prm_addr_n;
  wire [8:0] prm_slice = prm_base(cur_stage) + {2'b0, prm_addr_obs};
  //  SYNC banked read: all 16 banks at prm_slice, one cycle late --
  //  wl_accel_core's prm_we_d pipe consumes the data on the matching edge
  reg [107:0] prm_rd_q [0:15];
  genvar gpb;
  generate
    for (gpb = 0; gpb < 16; gpb = gpb + 1) begin : G_PRMB
      //  BLOCK RAM with a registered read (prm_rd_q). As distributed RAM
      //  the 16 banks would cost ~14k LUTs plus high-fanout address nets.
      (* ram_style = "block" *) reg [107:0] mem [0:PRM_TOT-1];
      always @(posedge clk) begin
        if (prm_wr_en && prm_wr_bank == gpb[3:0]) mem[prm_wr_addr] <= prm_wr_word;
        prm_rd_q[gpb] <= mem[prm_slice];
      end
    end
  endgenerate
  reg  [2*BP*16-1:0] prm_m0_in;
  reg  [2*BP*6-1:0]  prm_sh_in;
  reg  [2*BP*32-1:0] prm_bs_in;
  integer pi;
  always @* begin
    if (cur_stage == 4'd6) begin
      for (pi = 0; pi < 2*BP; pi = pi + 1) begin
        prm_m0_in[pi*16 +: 16] = ctx_m0;
        prm_sh_in[pi*6  +: 6]  = ctx_sh;
        prm_bs_in[pi*32 +: 32] = 32'd0;
      end
    end else begin
      for (pi = 0; pi < 16; pi = pi + 1) begin
        //  word: {bias_odd[32], bias_even[32], sh_odd[6], sh_even[6],
        //         m0_odd[16], m0_even[16]}
        prm_m0_in[(2*pi)*16   +: 16] = prm_rd_q[pi][15:0];
        prm_m0_in[(2*pi+1)*16 +: 16] = prm_rd_q[pi][31:16];
        prm_sh_in[(2*pi)*6    +: 6]  = prm_rd_q[pi][37:32];
        prm_sh_in[(2*pi+1)*6  +: 6]  = prm_rd_q[pi][43:38];
        prm_bs_in[(2*pi)*32   +: 32] = prm_rd_q[pi][75:44];
        prm_bs_in[(2*pi+1)*32 +: 32] = prm_rd_q[pi][107:76];
      end
    end
  end

  //  LN gamma/beta provider
  //  SYNC banked read (ln_beat is the EARLY apply beat): each lane bank
  //  returns its {beta, gamma} one cycle later -- exactly when the apply
  //  row asserts
  wire [LANES*18-1:0] ln_gamma;
  wire [LANES*32-1:0] ln_beta;
  genvar glw;
  generate
    for (glw = 0; glw < LANES; glw = glw + 1) begin : G_LNWB
      //  BLOCK RAM per lane, read registered (q).
      (* ram_style = "block" *) reg [49:0] mem [0:95];   // bank 2 = final LN
      reg [49:0] q;
      always @(posedge clk) begin
        if (lnw_wr_en && (glw[4:1] == lnw_wr_lane[4:1]))
          mem[lnw_wr_addr] <= glw[0] ? lnw_wr_word[99:50]
                                     : lnw_wr_word[49:0];
        q <= mem[{ln_ph_n == 2'd2, ln_sel_n && ln_ph_n != 2'd2, ln_beat[4:0]}];   // next-pass view
      end
      assign ln_gamma[glw*18 +: 18] = q[17:0];
      assign ln_beta [glw*32 +: 32] = q[49:18];
    end
  endgenerate

  // ================= head row of the weight FIFO ===========================
  wire [BP*A_W+BP-1:0] wsf = wf_front;
  // ================= PTF alpha stores =====================================
  //  2-bit-per-channel tables (ln1, ln2, res-an) x D channels.
  //  Each is tiny (768 x 2b = 1.5 Kb per page) so a LUTRAM per table is
  //  right; they are read COMBINATIONALLY at a beat index and registered
  //  once (ln_alpha_st / ln_alpha_ap / res_ao_r / res_an_r).
  //  Two DIFFERENT read indices are needed for LN: the stats pass walks
  //  ln_st_beat while the apply pass walks ln_beat (wl_layernorm exports
  //  both) -- a single-port table would corrupt one of them.
  //  Loaded over the SAME const stream as gamma/beta: type 6 blob,
  //  payload = 8 bits per beat lane, {an,ao,ln2,ln1} 2 bits each.
  reg  [LANES*2-1:0] ln_alpha_st, ln_alpha_ap, res_ao_r, res_an_r;
  //  DOUBLE-BUFFERED by target-layer parity: the PS streams layer li+1's
  //  alpha blob during li's FC2 window, but li's RES2 (stage 13) reads
  //  alphas AFTER that window opens, so a single buffer would be
  //  overwritten while still in use. Writes land in
  //  page cc_tgt[0]; reads use page cur_layer[0] -- never the same page
  //  while a layer runs (layers advance by 1).
  wire alp_rpg = cur_layer[0];
  wire alp_rpg_ln = ln_lay_n[0];   // LN alphas of the NEXT pass (page of ln_lay_n)
  genvar al;
  generate
    for (al = 0; al < LANES; al = al + 1) begin : G_ALP
      //  Residual alphas:
      //     res1_ao = ln1_alpha        res1_an = ln2_alpha
      //     res2_ao = ln2_alpha        res2_an = NEXT layer's ln1_alpha
      //  ln1/ln2 alphas are already loaded here, so ao comes from the ln
      //  tables; only `an` needs its own store. HOST CONVENTION: blob field
      //  an = next-layer ln1_alpha (for layer 11: the exporter's final
      //  r2_an page); blob field ao is IGNORED.
      (* ram_style = "distributed" *) reg [1:0] m_l1a [0:63];
      (* ram_style = "distributed" *) reg [1:0] m_l1s [0:63];
      (* ram_style = "distributed" *) reg [1:0] m_l2a [0:63];
      (* ram_style = "distributed" *) reg [1:0] m_l2s [0:63];
      (* ram_style = "distributed" *) reg [1:0] m_ran [0:63];
      //  final-LN alpha = layer-11 `an` field, read at the LN beats
      (* ram_style = "distributed" *) reg [1:0] m_rna [0:63];
      (* ram_style = "distributed" *) reg [1:0] m_rns [0:63];
      wire       mine = (al[4] == alp_wsel[0]);
      wire [5:0] wa   = {alp_wpage, alp_wsel[5:1]};
      wire [6:0] bb   = al[3:0]*8;
      //  both res fields read at ONE address, so each table needs only two
      //  read ports (ln index + res index)
      wire [1:0] l1a_res = m_l1a[{alp_rpg, res_beat_w[4:0]}];
      wire [1:0] l2a_res = m_l2a[{alp_rpg, res_beat_w[4:0]}];
      wire [1:0] ran_res = m_ran[{alp_rpg, res_beat_w[4:0]}];
      always @(posedge clk) begin
        if (alp_we && mine) begin
          m_l1a[wa] <= alp_wdata[bb   +: 2];
          m_l1s[wa] <= alp_wdata[bb   +: 2];
          m_l2a[wa] <= alp_wdata[bb+2 +: 2];
          m_l2s[wa] <= alp_wdata[bb+2 +: 2];
          m_ran[wa] <= alp_wdata[bb+6 +: 2];
          m_rna[wa] <= alp_wdata[bb+6 +: 2];
          m_rns[wa] <= alp_wdata[bb+6 +: 2];
        end
        ln_alpha_ap[al*2 +: 2] <= (ln_ph_n == 2'd2) ? m_rna[{alp_rpg_ln, ln_beat[4:0]}] :      // next-pass view
                                  ln_sel_n ? m_l2a[{alp_rpg_ln, ln_beat[4:0]}]
                                           : m_l1a[{alp_rpg_ln, ln_beat[4:0]}];
        ln_alpha_st[al*2 +: 2] <= (ln_ph_n == 2'd2) ? m_rns[{alp_rpg_ln, ln_st_beat_w[4:0]}] :
                                  ln_sel_n ? m_l2s[{alp_rpg_ln, ln_st_beat_w[4:0]}]
                                           : m_l1s[{alp_rpg_ln, ln_st_beat_w[4:0]}];
        //  front RES (phase 0, cur_layer 0 -> page 0): ao 0, an ln1
        res_ao_r[al*2 +: 2]    <= (phase == 2'd0) ? 2'd0 :
                                  res_which_obs ? l2a_res : l1a_res;
        res_an_r[al*2 +: 2]    <= (phase == 2'd0) ? l1a_res :
                                  res_which_obs ? ran_res : l2a_res;
      end
    end
  endgenerate

  //  MAXBLK = block-sets per row of the widest GEMM. It is derived from the
  //  shape and the column count C, never a literal (48 at the ViT-B shape
  //  with C=2): $clog2(MAXBLK*C) sizes the prm address of wl_sequencer, so
  //  a fixed value breaks its part-selects at other column counts.
  wl_accel_core #(.BP(BP), .R(R), .C(C), .MT(256), .MTOK(MTOK), .D(D),
                 .D_ATTN(D_ATTN), .DFF(DFF), .HEADS(HEADS), .NSMX(`SYS_NSMX), .PE_K(PE_K), .EH(EH),
                 .MAXBLK(MAXB), .LANES(LANES)) u_seq (   // MAXB >= head blocks
    .clk(clk), .rst_n(rst_n), .start(start & glut_loaded & alp_loaded),
    .merge_after(merge_after),
    .busy(busy), .done(done),
    .ws_valid(ws_valid), .ws_pop(ws_pop),
    .prm_ready(prm_ready), .ws_ok(ws_ok),
    .ws_a_row(wsf[BP*A_W+BP-1:BP]), .ws_sf_row(wsf[BP-1:0]),
    .prm_m0_in(prm_m0_in), .prm_sh_in(prm_sh_in), .prm_bias_in(prm_bs_in),
    .prm_sel(), .prm_blk(),
    .res_m0(16'sd16384), .res_sh(6'd14),           // not used by the core
    .sc_m0(16'sd16384),  .sc_ts(6'd15),            // not used by the core
    //  ---- per-layer / per-pass constants ----
    .ln_m0(ln_m0), .ln_sh(ln_sh), .ln_zp(ln_zp), .ln_zp_in(ln_zp_in),
    .ln_alpha_st(ln_alpha_st), .ln_alpha_ap(ln_alpha_ap),
    .eng_zp_out(eng_zp_out), .smx_cz(smx_cz),
    .sx_m0_c(sx_m0_c), .sx_sh_c(sx_sh_c), .sx_zp_c(sx_zp_c),
    .res_m0a(res_m0a), .res_m0b(res_m0b), .res_ts(res_ts),
    .res_zpo(res_zpo), .res_zpy(res_zpy), .res_zpn(res_zpn),
    .res_ao(res_ao_r), .res_an(res_an_r),
    .ln_gamma(ln_gamma), .ln_beta(ln_beta),
    .sx_lut_we(1'b0), .sx_lut_addr(11'd0), .sx_lut_data(32'd0),  // not used: tied off
    .gl_lut_we(gl_lut_we), .gl_lut_addr(gl_lut_addr), .gl_lut_data(gl_lut_data),
    .ld_en(cc_st == CC_GX && cc_beat && gx_half), .ld_tok(gx_tok),
    .ld_sub(gx_sub), .ld_row({s_cc_tdata, gx_lo}),
    //  front/back control (CSR 0x1C mode, type-5 destination, 0x08 logits)
    .ld_dst(gx_dst), .run_front(run_front_r), .run_back(run_back_r), .phase_o(phase),
    .y_rd_en(y_rd_en), .y_rd_tok(yr_tok), .y_rd_sub(yr_sub), .y_rd_b(yrd_b),
    .y_rd_a(yrd_a), .y_row(y_row),
    .moe_mask(moe_mask_r), .x_go(seq_x_go), .x_n(x_req_n), .x_resume(seq_x_resume), .x_pause(x_pause_w),
    .cur_layer(cur_layer), .cur_stage(cur_stage), .m_cur(),
    .ln_sel_o(ln_sel_obs), .ln_go_o(ln_go_obs), .prm_addr_o(prm_addr_n),
    .ln_beat(ln_beat), .ln_st_beat(ln_st_beat_w),
    .res_beat(res_beat_w), .res_which_o(res_which_obs),
    //  K/V DRAM staging passthrough
    .kvo_tvalid(kvo_tvalid), .kvo_tready(kvo_tready), .kvo_tdata(kvo_tdata),
    .kvo_tlast(kvo_tlast),
    .kvi_tvalid(kvi_tvalid), .kvi_tready(kvi_tready), .kvi_tdata(kvi_tdata)
  );
endmodule
