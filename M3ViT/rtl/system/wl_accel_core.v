// ============================================================================
//  wl_accel_core.v -- the accelerator core: sequencer, GEMM engine, softmax /
//  LayerNorm / GELU / residual units and the feature-map buffer wired into
//  one module.
//
//  Composition (the shape reaches every unit through parameters only):
//     wl_sequencer     MAIN matrix FSM (schedule, chunks, params, engine)
//     wl_seq_coproc    RES / GEL / CAP streamers
//     wl_seq_route     stage -> buffer routing
//     wl_proj_engine   GEMM engine (+ wl_ctrl inside)
//     wl_softmax       softmax unit, one head at a time
//     wl_layernorm     LayerNorm block with the residual buffer inside
//     wl_residual      residual requant-add, followed by wl_merge_write
//     wl_gelu          GELU unit; wl_gelu_lut = tables fused into the FC1 capture
//     wl_vcolsum       runtime V column sums (SV-pass bias)
//     wl_fmbuf         on-chip feature-map (FM) buffer, regions A and B
//
//  The weight stream is EXTERNAL (ws_*): the projection weights come from
//  DRAM through wl_system. K and V are captured to DRAM over kvo_*,
//  re-organized by the PS into weight rows, and return through the same
//  weight stream.
//
//  MERGE: merge_after holds the block index after which tokens are
//  pair-merged (MERGE_OFF in wl_sequencer = no merge). Register write, same
//  bitstream.
// ============================================================================
`include "vit_wl_params.vh"

module wl_accel_core #(
  parameter BP     = `WL_B,
  parameter R      = `WL_R,
  parameter C      = `WL_C,
  parameter MT     = 256,             // holds 197 rows in ONE pass (m_rows
                                      // live)
  parameter MTOK   = `VIT_TOKENS,
  parameter D      = `VIT_D,
  parameter D_ATTN = `VIT_D_ATTN,
  parameter DFF    = `VIT_DFF,
  parameter HEADS  = `VIT_HEADS,
  parameter DH     = D_ATTN/HEADS,
  parameter NSMX   = 4,
  parameter MAXBLK = 48,
  parameter LANES  = 32,
  parameter A_W    = `A_W,
  parameter PMACV_W= `PMACV_W,
  parameter FM_W   = `FM_W,
  parameter PE_K   = `VIT_PE_K,          // patch-embed K
  parameter EH     = `VIT_EH             // expert hidden width
)(
  input  wire clk,
  input  wire rst_n,
  input  wire start,
  input  wire [3:0] merge_after,
  output wire busy,
  output wire done,

  // ---- weight stream (DRAM in the system, TB in simulation) ----
  input  wire        ws_valid,
  output wire        ws_pop,
  input  wire [BP*A_W-1:0] ws_a_row,
  input  wire [BP-1:0]     ws_sf_row,
  //  system gates (tie 1 when the provider is combinational, as in a test bench)
  input  wire        prm_ready,
  input  wire        ws_ok,

  // ---- requant constants, addressed by the MAIN FSM ----
  input  wire [2*BP*16-1:0] prm_m0_in,
  input  wire [2*BP*6-1:0]  prm_sh_in,
  input  wire [2*BP*32-1:0] prm_bias_in,
  output wire [2:0]  prm_sel,
  output wire [6:0]  prm_blk,

  // ---- LayerNorm constants ----
  input  wire signed [15:0] res_m0,   // not used by this module
  input  wire        [5:0]  res_sh,
  input  wire signed [15:0] ln_m0,
  input  wire        [5:0]  ln_sh,
  //  ---- per-layer / per-pass constants (the provider muxes them, like ln_m0) --
  input  wire signed [15:0] ln_zp,       // LN OUTPUT zero-point (uint8 codes)
  input  wire signed [15:0] ln_zp_in,    // LN INPUT zp (u8 -> 9b recenter)
  input  wire [LANES*2-1:0] ln_alpha_st, // PTF alpha slice @ ln_st_beat
  input  wire [LANES*2-1:0] ln_alpha_ap, // PTF alpha slice @ ln_beat
  input  wire signed [15:0] eng_zp_out,  // engine requant output zp (per pass)
  input  wire signed [63:0] smx_cz,      // shiftmax cz (per layer)
  input  wire signed [15:0] sx_m0_c,     // score requant M0 (QKt -> attn codes)
  input  wire        [5:0]  sx_sh_c,
  input  wire signed [15:0] sx_zp_c,
  input  wire signed [17:0] res_m0a,     // residual dual-M0 (TS-aligned)
  input  wire signed [17:0] res_m0b,
  input  wire        [5:0]  res_ts,
  input  wire signed [15:0] res_zpo,
  input  wire signed [15:0] res_zpy,
  input  wire signed [15:0] res_zpn,
  input  wire [LANES*2-1:0] res_ao,      // residual alpha_old slice @ res_beat
  input  wire [LANES*2-1:0] res_an,      // residual alpha_new slice
  input  wire [LANES*18-1:0] ln_gamma,   // Q12 int18 (gamma to 77k)
  input  wire [LANES*32-1:0] ln_beta,

  // ---- score->exp-index map (not used: during QKt the engine's output
  //      quantizer requantizes the scores with sx_m0_c / sx_sh_c / sx_zp_c) ----
  input  wire signed [15:0] sc_m0,
  input  wire        [5:0]  sc_ts,

  // ---- nonlinear LUT load ----
  input  wire        sx_lut_we,
  input  wire [10:0] sx_lut_addr,
  input  wire [31:0] sx_lut_data,
  input  wire        gl_lut_we,
  input  wire [7:0]  gl_lut_addr,
  input  wire [7:0]  gl_lut_data,

  // ---- initial token load (patch-embed output into the residual stream) ----
  input  wire        ld_en,
  //  ld_dst selects the load target -- 0 residual x (LN block), 1 FM region A
  //  (image pixels), 2 FM region B (CLS row)
  input  wire [1:0]  ld_dst,
  input  wire        run_front,         // patch embedding + front residual
  input  wire        run_back,          // final LayerNorm + classifier
  output wire [1:0]  phase_o,           // 0 front, 1 layers, 2 back
  input  wire [8:0]  ld_tok,
  input  wire [5:0]  ld_sub,
  input  wire [LANES*8-1:0] ld_row,

  // ---- result readout (residual x inside the LN block, valid when !busy;
  //      2-cycle latency; shares the LN read path, which is idle once done) ----
  input  wire        y_rd_en,
  input  wire [8:0]  y_rd_tok,
  input  wire [5:0]  y_rd_sub,
  //  y_rd_b = 1 reads region B instead (classifier logits, B row 0,
  //  NCLS/32 groups) through the GELU read port, idle once done; 1-cycle
  //  latency, held until the next B read (none while !busy)
  input  wire        y_rd_b,
  //  y_rd_a = 1 reads FM region A (MoE: LN2 rows / expert outputs while the sequencer is paused) through
  //  the RES addend port, idle during a pause; same 2-cycle latency as the x readout
  input  wire        y_rd_a,
  output wire [LANES*8-1:0] y_row,
  //  MoE control (see wl_sequencer)
  input  wire [11:0] moe_mask,
  input  wire        x_go,
  input  wire [8:0]  x_n,
  input  wire        x_resume,
  output wire        x_pause,

  // ---- observability ----
  output wire [3:0]  cur_layer,
  output wire [3:0]  cur_stage,
  output wire [8:0]  m_cur,
  //  system-wrapper hooks (synthesizable alternatives to hierarchical refs)
  output wire        ln_sel_o,        // which LN pass (constants select)
  output wire        ln_go_o,         // LN launch (blob-late error detect)
  output wire [$clog2(MAXBLK*C)-1:0] prm_addr_o,
  //  gamma/beta are PER-BEAT constants (32 channels each), so the
  //  supplier must know which apply beat is on the wire.
  output wire [5:0]  ln_beat,
  output wire [5:0]  ln_st_beat,   // stats-pass alpha address
  output wire [5:0]  res_beat,     // residual alpha address (= res_sub)
  output wire        res_which_o,  // which residual (const select)

  // ---- K/V DRAM staging (S2MM out / MM2S in) ----
  //  kvo: every capture beat (recentered SIGNED bytes), cg-major order ->
  //  DDR layout [plane][cg][tok]; head h = ONE contiguous range per plane.
  //  kvi: not consumed, kvi_tready is held low (K and V return through the
  //  weight stream).
  output wire        kvo_tvalid,
  input  wire        kvo_tready,
  output wire [LANES*8-1:0] kvo_tdata,
  output wire        kvo_tlast,    // final beat of each captured plane
  input  wire        kvi_tvalid,
  output wire        kvi_tready,
  input  wire [LANES*8-1:0] kvi_tdata
);
  // ================= MAIN FSM =============================================
  wire        e_start, prm_we;
  //  CW = width of the engine config/block ports. At C=1 one 32-wide N-block
  //  is one engine block, so FC1 has 96 blocks -> 7 bits. C=2 needs 6.
  localparam CW = (C == 1) ? 7 : 6;
  wire [6:0]  e_npass, e_nblocks;
  wire [8:0]  e_mrows;
  wire [$clog2(MAXBLK*C)-1:0] prm_addr;
  wire [1:0]  stage_kind;
  wire [3:0]  cur_head;
  wire [7:0]  row_base;
  wire        ln_go, ln_sel, smx_go, smx_clear, gel_go, cap_go, cap_sel_v;
  wire [3:0]  sv_head;
  wire        srv_go, srv_sel_v, res_go, res_sel;
  wire        ln_busy, smx_busy, gel_busy, cap_busy, res_busy;
  wire [4:0]  smx_ready;
  wire [8:0]  res_tok, res_rdtok;
  wire        res_merge;
  wire        e_busy, e_done, eng_ws_pop;
  wire [LANES*8-1:0] res_add_row;   // RES addend: Wo out (B) | FC2 out (A)
  wire        srv_busy;               // tied 0 (no on-chip serve)
  //  kv_ws_*: not driven. There is no on-chip K/V weight source: the weight
  //  rows of every stage come from the external stream (ws_*).
  wire        kv_ws_valid;
  wire [BP*A_W-1:0] kv_ws_a_row;
  wire [BP-1:0]     kv_ws_sf_row;
  //  K/V PATH (reference design, Sec. VI-B):
  //  K and V are written to DRAM by the capture tee below and re-organized by
  //  the PS into weight rows, which return through the ordinary weight stream
  //  (s_w0/s_w1 -> merge -> DI8MAC pack -> wf FIFO). No on-chip K/V store, no
  //  serve FIFO, no refill path: attention runs take ws_* like any projection.
  // ---- forward declarations (used by u_main/u_cop above their
  //      driving logic further down; implicit nets would mis-width rf_req_head)
  wire        rf_req;
  wire [3:0]  rf_req_head;
  wire        kv_head_ok;
  wire        kvo_stall;
  //  An attention run starts on the same weight-FIFO headroom rule as a
  //  projection (ws_ok); the back-pressure gate in wl_ctrl absorbs later gaps.
  wire        kv_full = ws_ok;

  //  No max_fanout on this 416-bit weight-stream bus: replicating a wide bus
  //  inside the tight pblock perturbs placement more than it shortens nets.
  wire        eng_ws_valid = ws_valid;
  wire [BP*A_W-1:0] eng_ws_a  = ws_a_row;
  wire [BP-1:0]     eng_ws_sf = ws_sf_row;
  assign ws_pop = eng_ws_pop;

  wl_sequencer #(.BP(BP), .R(R), .C(C), .MT(MT), .MTOK(MTOK), .D(D),
                .D_ATTN(D_ATTN), .DFF(DFF), .HEADS(HEADS), .PE_K(PE_K), .EH(EH),
                .MAXBLK(MAXBLK), .NSMX(NSMX)) u_main (
    .clk(clk), .rst_n(rst_n), .start(start), .merge_after(merge_after),
    .busy(busy), .done(done),
    .e_start(e_start), .e_npass(e_npass), .e_nblocks(e_nblocks),
    .e_mrows(e_mrows),
    .e_busy(e_busy), .e_done(e_done),
    .prm_we(prm_we), .prm_addr(prm_addr), .prm_sel(prm_sel), .prm_blk(prm_blk),
    .cur_stage_kind(stage_kind), .cur_stage(cur_stage), .cur_layer(cur_layer),
    .cur_head(cur_head), .row_base(row_base), .m_cur(m_cur),
    .ln_go(ln_go), .ln_busy(ln_busy), .ln_sel(ln_sel),
    .smx_go(smx_go), .smx_clear(smx_clear), .sv_head(sv_head),
    .smx_busy(smx_busy), .smx_ready(smx_ready),
    .gel_go(gel_go), .gel_busy(gel_busy),
    .cap_go(cap_go), .cap_sel_v(cap_sel_v), .cap_busy(cap_busy),
    .srv_go(srv_go), .srv_sel_v(srv_sel_v), .srv_busy(srv_busy),
    .rf_req(rf_req), .rf_req_head(rf_req_head), .kv_head_ok(kv_head_ok),
    .kv_full(kv_full), .prm_ready(prm_ready), .ws_ok(ws_ok),
    .res_go(res_go), .res_sel(res_sel), .res_merge(res_merge),
    .res_busy(res_busy), .res_tok(res_tok),
    .run_front(run_front), .run_back(run_back), .phase(phase_o),
    .moe_mask(moe_mask), .x_go(x_go), .x_n(x_n), .x_resume(x_resume), .x_pause(x_pause)
  );

  // ================= routing decode =======================================
  wire [1:0] src_sel, dst_sel;
  wire       uses_engine, f_region_v, res_go_here, ln_go_here;
  wl_seq_route #(.PE_IN_B(PE_K > D)) u_route (
    .stage(cur_stage), .src_sel(src_sel), .dst_sel(dst_sel),
    .uses_engine(uses_engine), .f_region_v(f_region_v),
    .res_go_here(res_go_here), .ln_go_here(ln_go_here)
  );

  // ================= co-processors ========================================
  wire        res_valid, gel_valid, cap_valid, cap_is_v;
  wire [5:0]  res_sub;
  wire        res_which;
  wire [19:0] gel_idx;
  wire [8:0]  cap_tok;
  wire [4:0]  cap_chgrp;
  //  probability writes from the softmax unit into the FM buffer (region B)
  wire        pw_en, pw_bank;
  wire [19:0] pw_addr;
  wire [LANES*8-1:0] pw_data;
  wire        gl_ov;
  wire [LANES*8-1:0] gl_out_row;

  wl_seq_coproc #(.BP(BP), .D(D), .D_ATTN(D_ATTN), .DFF(DFF),
                       .HEADS(HEADS), .LANES(LANES), .NSMX(NSMX)) u_cop (
    .clk(clk), .rst_n(rst_n), .m_cur(m_cur),
    .res_go(res_go), .res_sel(res_sel), .res_merge(res_merge),
    .res_busy(res_busy),
    .res_valid(res_valid), .res_rdtok(res_rdtok), .res_tok(res_tok),
    .res_sub(res_sub), .res_which(res_which),
    .gel_go(gel_go), .gel_busy(gel_busy), .gel_valid(gel_valid),
    .gel_idx(gel_idx), .gel_out_valid(gl_ov),
    .cap_go(cap_go), .cap_sel_v(cap_sel_v), .cap_busy(cap_busy),
    .cap_stall(kvo_stall),
    .cap_valid(cap_valid), .cap_is_v(cap_is_v), .cap_tok(cap_tok),
    .cap_chgrp(cap_chgrp)
  );

  // ================= LayerNorm ============================================
  //  The LN streamer, the LN unit and the residual buffer live in ONE
  //  block, wl_layernorm (u_lnb, instanced after the residual merge path
  //  below). Only its output port to the FM buffer is declared here.
  wire        ln_wr_en;
  wire [8:0]  ln_wr_tok;
  wire [5:0]  ln_wr_sub;
  wire [LANES*8-1:0] ln_wr_row;

  // ================= engine ==============================================
  wire        fm_req;
  wire [$clog2(MT)-1:0] fm_row;
  wire [5:0]  fm_kblk;
  wire [R*BP*FM_W-1:0] fm_slice;
  wire [C-1:0] o_valid, raw_valid;
  wire [C*2*BP*8-1:0] o_row;
  wire [C*CW-1:0] o_block;
  wire [C*$clog2(MT)-1:0] o_mrow;
  wire [C*BP*PMACV_W-1:0] raw_out1, raw_out2;

  //  fm_slice_q: one register between the FM buffer read and the grid's
  //  DSP inputs. wl_ctrl covers the whole FM read latency through FM_LAT
  //  (set at the u_eng instance below) and shifts its flag pipeline to
  //  match.
  reg [R*BP*FM_W-1:0] fm_slice_q;
  //  GLOBAL FM RECENTER: buffers store u8 codes; the engine
  //  FM port is int8. u8 - 128 == flip MSB per byte; the (128-zp)*colsum(W)
  //  residue is folded into the prm bias host-side.
  always @(posedge clk) fm_slice_q <= fm_slice ^ {(R*BP){8'h80}};

  //  prm interface contract: the provider's read is SYNC --
  //  prm_m0/sh/bias arrive ONE CYCLE after prm_addr (wl_system keeps the
  //  prm store in banked block RAM; test-bench providers register their
  //  outputs to match). The engine's write strobe/address
  //  are therefore delayed one stage so data and address pair correctly.
  reg                           prm_we_d;
  reg [$clog2(MAXBLK*C)-1:0]    prm_addr_d;
  always @(posedge clk) begin
    if (!rst_n) prm_we_d <= 1'b0;
    else        prm_we_d <= prm_we;
    prm_addr_d <= prm_addr;
  end

  //  Runtime V column sums -> SV-pass dynamic prm bias
  //  (128*colsum(Vhat), from wl_vcolsum). clr at the Wv pass
  //  start; read addressed by the LIVE prm_addr (sync, same contract as
  //  the external provider) and muxed into the engine prm bias during the
  //  SV stage's prm writes. rd_chgrp = head*2 + addr[0] (DH=64 = 2 groups,
  //  SV prm lanes are linear pch order).
  wire signed [LANES*24-1:0] vc_bias;   // driven by u_vcs below
  wire [2*BP*32-1:0] prm_bias_eff;
  genvar vb;
  generate
    for (vb = 0; vb < 2*BP; vb = vb + 1) begin : G_VCB
      assign prm_bias_eff[vb*32 +: 32] =
        (cur_stage == 4'd6)
          ? {{8{vc_bias[vb*24+23]}}, vc_bias[vb*24 +: 24]}
          : prm_bias_in[vb*32 +: 32];
    end
  endgenerate

  wl_proj_engine #(.BP(BP), .R(R), .C(C), .MT(MT), .MAXBLK(MAXBLK),
                   .CW(CW), .FM_LAT(3)) u_eng (   // FM read latency 3: wl_fmbuf input registers, read, fm_slice_q
    .clk(clk), .rst_n(rst_n),
    .start(e_start), .npass(e_npass[CW-1:0]), .nblocks(e_nblocks[CW-1:0]),
    .m_rows(e_mrows[$clog2(MT):0]),
    .busy(e_busy), .done(e_done),
    .prm_we(prm_we_d), .prm_addr(prm_addr_d),
    .prm_m0(prm_m0_in), .prm_sh(prm_sh_in), .prm_bias(prm_bias_eff),
    //  during QKt the output quantizer IS the score requant (the
    //  reference design's Aligner & Quantizer): per-tensor M0/SH, bias 0, score zp
    .zp_out((stage_kind == 2'd1) ? sx_zp_c : eng_zp_out),
    .rq_ovr(stage_kind == 2'd1), .ovr_m0(sx_m0_c), .ovr_sh(sx_sh_c),
    //  FC2 is the ONLY stage whose -128-recenter drift exceeds the PMACV
    //  field (zp_in=2 -> 126*colsum reaches 10.4M > 2^21); the host folds
    //  the drift into the prm bias, so one mod-2^22 wrap of (acc+bias)
    //  recovers the true value exactly. All other stages stay WIDE (FC1's
    //  bias folds legitimately reach 2^28 and must not wrap).
    .rq_wrap(cur_stage == 4'd12),
    .fm_req(fm_req), .fm_row(fm_row), .fm_kblk(fm_kblk), .fm_slice(fm_slice_q),
    .ws_valid(eng_ws_valid), .ws_pop(eng_ws_pop),
    .ws_a_row(eng_ws_a), .ws_sf_row(eng_ws_sf),
    .o_valid(o_valid), .o_row(o_row), .o_block(o_block), .o_mrow(o_mrow),
    .raw_valid(raw_valid), .raw_out1(raw_out1), .raw_out2(raw_out2)
  );

  //  The residual addend (Wo output for res1, FC2 output for res2) comes
  //  from the FM buffer's RES addend port, driven by the RES beat — NOT from
  //  fm_slice: the engine is idle during residual passes, so its FM reads
  //  never fire. (res_add_row is assigned by the buffer instance.)

  //  Y readout data: the LN block's read path returns the row 2 cycles after
  //  the request. After done the LN streamer is idle, so the path is free
  //  for the readout (y_row_ln).
  assign res_beat    = res_sub;
  assign res_which_o = res_which;
  assign ln_sel_o   = ln_sel;
  assign ln_go_o    = ln_go;
  assign prm_addr_o = prm_addr;

  // ================= GELU =================================================
  //  ALIGNMENT: the FM buffer's read is registered, so the row for gel_idx
  //  arrives after gel_valid -- the unit's in_valid is the DELAYED valid
  //  (gel_valid_q3). The write-back index rides WITH the row: an 8-deep
  //  index queue pushed in request order, popped at out_valid (in-order
  //  stream, latency-agnostic).
  wire [LANES*8-1:0] gl_in_row;
  //  logits readout shares the B-side GELU read port (see y_rd_b)
  wire [LANES*8-1:0] y_row_ln;
  wire        lg_rd   = y_rd_en && y_rd_b;
  wire [19:0] lg_idx  = y_rd_tok*(DFF/LANES) + y_rd_sub;
  assign y_row = y_rd_a ? res_add_row : y_rd_b ? gl_in_row : y_row_ln;   // y_rd_a: region A
  wire        ya_rd  = y_rd_en && y_rd_a;
  reg         gel_valid_q;
  reg  [19:0] gel_idx_q;
  reg  [19:0] gq [0:7];
  reg  [2:0]  gq_w, gq_r;
  //  gl_in_q: one register between the FM buffer read and the LUT lookup.
  //  The index queue is latency-agnostic (pop on out_valid), so the stage
  //  needs no alignment changes.
  reg               gel_valid_q2, gel_valid_q3;   // valid delayed to the gl_in_q row
  reg [LANES*8-1:0] gl_in_q;
  always @(posedge clk) begin
    if (!rst_n || gel_go) begin
      gel_valid_q <= 0; gel_valid_q2 <= 0; gel_valid_q3 <= 0; gq_w <= 0; gq_r <= 0; gel_idx_q <= 0;
    end else begin
      gel_valid_q  <= gel_valid;
      gel_valid_q2 <= gel_valid_q;
      gel_valid_q3 <= gel_valid_q2;
      gel_idx_q    <= gel_idx;
      if (gel_valid_q) begin gq[gq_w] <= gel_idx_q; gq_w <= gq_w + 1; end
      if (gl_ov)       gq_r <= gq_r + 1;
    end
  end
  always @(posedge clk) gl_in_q <= gl_in_row;
  wire [19:0] gl_wr_idx = gq[gq_r];

  wl_gelu #(.LANES(LANES)) u_gl (
    .clk(clk), .rst_n(rst_n),
    .lut_we(gl_lut_we), .lut_addr(gl_lut_addr), .lut_data(gl_lut_data),
    .in_valid(gel_valid_q3), .in_row(gl_in_q),   // gel_valid_q3 is aligned with gl_in_q
    .out_valid(gl_ov), .out_row(gl_out_row)
  );

  // ================= buffers ==============================================
  //  K and V land in different slot ranges of FM region B so CAP can drain K
  //  while the V GEMM writes -- f_region_v selects the V range (see
  //  wl_seq_route).
  //
  //  HEAD OFFSETS. The engine is head-blind: wl_ctrl's fm_kblk is the PASS
  //  index (0 for QKt's single pass) and o_block counts from 0 (SV emits one
  //  block). The head placement lives here:
  //    QKt FM : head h's Q slice is B slot B_MID+h -> fm_kblk + B_MID + cur_head
  //    SV out : head h's ctx lands at A slot h     -> o_block + cur_head
  localparam integer DW = D/LANES;
  //  width-safe row index adapters (implicit zero-extend; the replicated
  //  zero-pad concat breaks when $clog2(MT) == 8)
  wire [7:0] fm_row_w = fm_row;
  wire [2*$clog2(MT)-1:0] o_mrow_p = o_mrow;      // zero-extended at C=1
  wire [7:0] o_mr0 = o_mrow_p[$clog2(MT)-1:0];
  wire [7:0] o_mr1 = o_mrow_p[2*$clog2(MT)-1:$clog2(MT)];
  //  Region offsets (slots of 64 channels, see wl_fmbuf):
  //  Q and the Wo output sit at B slots 12..23 (B_MID), K at 0..11, V at
  //  24..35; QKt reads head h's Q at B slot 12+h; ctx goes to A slot h.
  localparam [5:0] B_MID = DW/2;
  wire [5:0] fm_kblk_eff = fm_kblk +
                           ((stage_kind == 2'd1) ? (B_MID + {2'b0, cur_head}) : 6'd0);
  wire [5:0] f_off  = f_region_v          ? DW[5:0] :
                      (stage_kind == 2'd2) ? {2'b0, cur_head} :
                      (cur_stage == 4'd1 || cur_stage == 4'd7) ? B_MID : 6'd0;

  // ---- engine rows -> the two buffer banks ------------------------------
  //  The FM buffer has two 32-lane banks per 64-channel block (bank == column
  //  at C=2). At C=1 the engine emits one 32-wide N-block per row-set, so
  //  the bank is the low bit of the 32-block index -- taken AFTER the
  //  stage/region offset f_off, which is in 64-block units -- and the
  //  64-block index is the rest. The fused-GELU section and u_buf below
  //  see the same two-bank shape in both configurations.
  wire [1:0]          ov2;       // per-bank valid
  wire [2*2*BP*8-1:0] orow2;     // per-bank rows
  wire [11:0]         oblk2;     // per-bank 64-block index, offset applied
  wire [15:0]         omr2;      // per-bank row index
  generate if (C == 1) begin : G_C1_STEER
    wire [6:0] b32  = {1'b0, o_block[CW-1:0]} + {f_off, 1'b0};
    wire       bank = b32[0];
    wire [5:0] b64  = b32[6:1];
    assign ov2   = {o_valid[0] & bank, o_valid[0] & ~bank};
    assign orow2 = {o_row, o_row};
    assign oblk2 = {b64, b64};
    assign omr2  = {o_mr0, o_mr0};
  end else begin : G_C2_PASS
    assign ov2   = o_valid;
    assign orow2 = o_row;
    assign oblk2 = {o_block[11:6] + f_off, o_block[5:0] + f_off};
    assign omr2  = {o_mr1, o_mr0};
  end endgenerate

  // ================= Softmax ==============================================
  //  QKt(h) rows arrive 8-bit from the quantizer above (same
  //  two-bank {bank, row, slot} shape as every engine output), are stored as
  //  ONE head, then 32 lanes x 3 passes through an 8-kb reshape buffer; the
  //  probabilities go to the FM buffer, where SV reads them. Serial with the
  //  engine: QKt(h) -> softmax(h) -> SV(h) (wl_sequencer; reference design,
  //  Fig. 11).
  wl_softmax #(.MTOK(MTOK), .FH(DFF/64)) u_smx (
    .clk(clk), .rst_n(rst_n), .m_cur(m_cur), .cz_in(smx_cz),
    .collect_en(stage_kind == 2'd1), .ov2(ov2), .orow2(orow2),
    .oblk2(oblk2), .omr2(omr2), .row_base(row_base),
    .smx_go(smx_go), .smx_clear(smx_clear),
    .smx_busy(smx_busy), .smx_ready(smx_ready),
    .pw_en(pw_en), .pw_bank(pw_bank), .pw_addr(pw_addr), .pw_data(pw_data)
  );

  // ================= K/V capture ==========================================
  //  CAP reads the K and V planes out of the FM buffer. The rows feed the V
  //  column-sum unit and the kvo tee to DRAM.
  wire [LANES*8-1:0] cap_row;

  //  The FM buffer's capture read is REGISTERED and cap_row_q adds one
  //  register on the data, so cap_row_q for beat (tok, cg) arrives after CAP
  //  presents the indices. The consumers use the indices delayed to the _q3
  //  stage, which is aligned with cap_row_q.
  reg        cap_valid_q, cap_is_v_q, cap_valid_q2, cap_is_v_q2;
  reg        cap_valid_q3, cap_is_v_q3;              // stage aligned with cap_row_q
  reg [8:0]  cap_tok_q3;
  reg [4:0]  cap_chgrp_q3;
  reg [8:0]  cap_tok_q,  cap_tok_q2;
  reg [4:0]  cap_chgrp_q, cap_chgrp_q2;
  reg [LANES*8-1:0] cap_row_q;

  //  V column-sum unit (instance here, after the cap regs; its
  //  vc_bias wire + the SV prm mux live at the engine above)
  wl_vcolsum #(.DA(D_ATTN), .LANES(2*BP)) u_vcs (
    .clk(clk), .rst_n(rst_n),
    .clr(e_start && (cur_stage == 4'd3)),
    .cap_valid(cap_valid_q3), .cap_sel_v(cap_is_v_q3),   // _q3 is aligned with cap_row_q
    .cap_chgrp({1'b0, cap_chgrp_q3}),
    .cap_data(cap_row_q ^ {(2*BP){8'h80}}),
    .rd_chgrp({cur_head[3:0], 1'b0} + {5'd0, prm_addr[0]}),
    .bias_row(vc_bias));
  //  The valid shift is RESET: kvo_cnt, and through it kvo_stall and the
  //  CAP streamer, depend on cap_valid_q3 from the first edge after reset.
  always @(posedge clk) begin
    if (!rst_n) begin
      cap_valid_q <= 1'b0; cap_valid_q2 <= 1'b0; cap_valid_q3 <= 1'b0;
    end else begin
      cap_valid_q <= cap_valid;    cap_valid_q2 <= cap_valid_q;    cap_valid_q3 <= cap_valid_q2;
    end
    cap_is_v_q  <= cap_is_v;     cap_is_v_q2  <= cap_is_v_q;     cap_is_v_q3  <= cap_is_v_q2;
    cap_tok_q   <= cap_tok;      cap_tok_q2   <= cap_tok_q;      cap_tok_q3   <= cap_tok_q2;
    cap_chgrp_q <= cap_chgrp;    cap_chgrp_q2 <= cap_chgrp_q;    cap_chgrp_q3 <= cap_chgrp_q2;
    cap_row_q   <= cap_row;
  end

  // ================= K/V DRAM staging =====================================
  //  ---- kvo tee: recentered capture beats -> shallow skid -> AXIS out ----
  //  cap_stall throttles the CAP streamer against kvo_tready (a 128b DMA
  //  cannot absorb 256b/cyc bursts, and a deep FIFO would cost block RAM).
  //  Depth 8 LUTRAM; the almost-full level is set at kvo_stall below.
  reg  [LANES*8-1:0] kvo_fifo [0:7];
  reg  [2:0] kvo_wp, kvo_rp;
  reg  [3:0] kvo_cnt;
  reg  [7:0] kvo_lastmsk;              // tlast bit per slot (packed)
  //  The tee pushes on the _q3 stage, where cap_row_q holds the row.
  wire kvo_push = cap_valid_q3;
  wire kvo_pop  = kvo_tvalid && kvo_tready;
  assign kvo_tvalid = (kvo_cnt != 0);
  assign kvo_tdata  = kvo_fifo[kvo_rp];
  assign kvo_tlast  = kvo_lastmsk[kvo_rp];
  //  Three CAP stages are in flight after stall (_q, _q2, _q3) + the
  //  coproc's own cap_valid register, so almost-full is 4: the depth-8
  //  skid absorbs every beat already issued (4 + 4 = 8).
  assign kvo_stall = (kvo_cnt >= 4'd4);
  //  plane-final beat: cg-major => last beat is (cg==CAP_CG-1, tok==m_cur-1)
  //  plain Verilog-2001 localparam: synth_design parses .v as 2001 and
  //  rejects SV size-casts
  localparam [4:0] CG_LAST = D_ATTN/32 - 1;
  wire cap_last_beat = (cap_chgrp_q3 == CG_LAST) && ({1'b0,cap_tok_q3} + 10'd1 == {1'b0,m_cur});
  integer kf;
  always @(posedge clk) begin
    if (!rst_n) begin
      kvo_wp <= 0; kvo_rp <= 0; kvo_cnt <= 0; kvo_lastmsk <= 0;
    end else begin
      if (kvo_push) begin
        kvo_fifo[kvo_wp]    <= cap_row_q ^ {(2*BP){8'h80}};
        kvo_lastmsk[kvo_wp] <= cap_last_beat;
        kvo_wp <= kvo_wp + 1'b1;
      end
      if (kvo_pop) kvo_rp <= kvo_rp + 1'b1;
      kvo_cnt <= kvo_cnt + (kvo_push ? 4'd1 : 4'd0) - (kvo_pop ? 4'd1 : 4'd0);
    end
  end

  //  No on-chip K/V window and no refill: the PS owns the K/V re-organization.
  assign kv_head_ok = 1'b1;
  assign srv_busy   = 1'b0;
  assign kvi_tready = 1'b0;

  // ================= residual path ========================================
  //  Pipeline: the RES beat issues the operand read (residual x, in the LN
  //  block) and the addend read (FM buffer). Both rows are captured
  //  (rs_op_q / rs_ad_q), wl_residual computes the requant-add, then the
  //  MERGE unit (pool-in-the-pipe, G=1 registered bypass
  //  off the merge layer, G=2 pair-averaging during the merge layer's
  //  RES2). Write indices come from OUTPUT-side counters clocked by the
  //  merge unit's out_valid, so the whole elastic path needs no index
  //  delay bookkeeping.
  wire [LANES*8-1:0] rs_operand;
  reg  [LANES*8-1:0] rs_op_q, rs_op_q2, rs_ad_q;
  reg  [LANES*8-1:0] rs_op_d;                     // operand +1 stage, to meet the FM-buffer addend
  reg                res_valid_d;
  reg  signed [23:0] rs_p_q [0:LANES-1];
  reg  [LANES*8-1:0] rs_sum;
  reg         res_valid_q,  res_valid_q2, res_valid_q3, res_valid_q4;
  integer rl;
  always @(posedge clk) begin
    res_valid_d <= res_valid;   res_valid_q <= res_valid_d;   res_valid_q2 <= res_valid_q;
    res_valid_q3 <= res_valid_q2;  res_valid_q4 <= res_valid_q3;
    rs_ad_q  <= res_add_row;                     // capture stage: isolate the BRAM read
    rs_op_d  <= rs_operand;
    rs_op_q  <= rs_op_d;
    rs_op_q2 <= rs_op_q;
    //  rs_op_q/rs_ad_q are the capture stage in front of wl_residual
    //  below (dual-M0 PTF requant).
  end

  //  Residual beat: 4-stage wl_residual; the merge-side write counters
  //  are OUTPUT-clocked, so its latency needs no index
  //  bookkeeping. Alphas: provider sync-reads at res_beat (= res_sub, live
  //  with res_valid), lands +1, two register stages here -> consumed at
  //  the same edge as rs_op_q/rs_ad_q (res_valid_q2).
  reg [LANES*2-1:0] res_ao_q, res_an_q, res_ao_d, res_an_d;
  always @(posedge clk) begin res_ao_d <= res_ao; res_an_d <= res_an; res_ao_q <= res_ao_d; res_an_q <= res_an_d; end
  wire               rc_ov;
  wire [LANES*8-1:0] rc_row;
  wl_residual #(.LANES(LANES)) u_res (
    .clk(clk), .rst_n(rst_n),
    .m0a(res_m0a), .m0b(res_m0b), .ts(res_ts),
    .zp_old(res_zpo), .zp_y(res_zpy), .zp_new(res_zpn),
    .in_valid(res_valid_q2), .old_row(rs_op_q), .y_row(rs_ad_q),
    .ao_flat(res_ao_q), .an_flat(res_an_q),
    .out_valid(rc_ov), .out_row(rc_row));

  //  merge unit + output-side write counters
  reg         res_merge_lat;
  wire        mrg_ov;
  //  (mrg_row declared at the u_mrg instance below: it is the XOR-
  //   corrected u8 view of the merge output)
  reg  [8:0]  mw_tok;
  reg  [5:0]  mw_sub;
  always @(posedge clk) begin
    if (!rst_n) begin res_merge_lat <= 0; mw_tok <= 0; mw_sub <= 0; end
    else begin
      if (res_go) begin
        res_merge_lat <= res_merge; mw_tok <= 0; mw_sub <= 0;
      end else if (mrg_ov) begin
        if (mw_sub + 1 == DW[5:0]) begin mw_sub <= 0; mw_tok <= mw_tok + 1; end
        else mw_sub <= mw_sub + 1;
      end
    end
  end
  //  DOMAIN: wl_merge_write averages in SIGNED int8, but this position is
  //  between two UINT8 code stages (wl_residual emits uint8 codes with +zp;
  //  the residual buffer stores u8). The MSB flip is
  //  the standard u8<->i8 bijection: mean_i8(a^0x80, b^0x80)^0x80 ==
  //  mean_u8(a, b). At G=1 (merge off) the two flips cancel.
  wire [LANES*8-1:0] mrg_row_i8;
  wl_merge_write #(.LANES(LANES)) u_mrg (
    .clk(clk), .rst_n(rst_n),
    .cfg_g(res_merge_lat ? 2'd2 : 2'd1),
    .in_valid(rc_ov), .in_last(1'b0), .in_row(rc_row ^ {LANES{8'h80}}),
    .out_valid(mrg_ov), .out_row(mrg_row_i8)
  );
  wire [LANES*8-1:0] mrg_row = mrg_row_i8 ^ {LANES{8'h80}};

  // ================= LayerNorm block + residual buffer ====================
  //  One residual copy inside the LN block, updated in place
  //  by the residual path (RES operand read -> wl_residual -> merge ->
  //  write back to the same token). The LN pass that follows a residual is
  //  fed from that residual stream (gate_res, res_busy).
  wl_layernorm #(.D(D), .LANES(LANES), .CW(9), .MTOK(MTOK)) u_lnb (
    .clk(clk), .rst_n(rst_n), .m_cur(m_cur),
    .ln_go(ln_go), .res_tok(res_tok),
    .gate_res(ln_sel | (cur_layer != 0)), .res_busy(res_busy), .ln_zp_in(ln_zp_in),   // stream-fed LN
    .ln_busy(ln_busy),
    .ln_m0(ln_m0), .ln_sh(ln_sh), .ln_zp(ln_zp),
    .ln_gamma(ln_gamma), .ln_beta(ln_beta),
    .ln_alpha_st(ln_alpha_st), .ln_alpha_ap(ln_alpha_ap),
    .ln_st_beat(ln_st_beat), .ln_beat(ln_beat),
    .ln_wr_en(ln_wr_en), .ln_wr_tok(ln_wr_tok), .ln_wr_sub(ln_wr_sub),
    .ln_wr_row(ln_wr_row),
    .ld_en(ld_en && ld_dst == 2'd0), .ld_ln(!run_front), .ld_tok(ld_tok), .ld_sub(ld_sub), .ld_row(ld_row),
    .rs_rd_en(res_valid), .rs_rd_tok(res_rdtok), .rs_rd_sub(res_sub),
    .rs_rd_row(rs_operand),
    .rs_wr_en(mrg_ov), .rs_wr_tok(mw_tok), .rs_wr_sub(mw_sub),
    .rs_wr_row(mrg_row),
    .y_rd_en(y_rd_en && !y_rd_b && !y_rd_a), .y_rd_tok(y_rd_tok), .y_rd_sub(y_rd_sub),
    .y_row(y_row_ln)
  );

  //  rq_sh shifts an addend product by res_sh (a TOTAL shift, not
  //  15+shift) and sat8 saturates to int8. Neither function is called in
  //  this module.
  function signed [8:0] rq_sh;                   // addend product -> int9
    input signed [23:0] p;
    begin
      rq_sh = p >>> res_sh;
    end
  endfunction
  function [7:0] sat8;
    input signed [9:0] v;
    begin
      sat8 = (v >  9'sd127) ? 8'd127 : (v < -9'sd128) ? 8'h80 : v[7:0];
    end
  endfunction

  // ---- GELU fused into the FC1 output capture --------------------------
  //  FC1's engine rows pass through 256x8 lookup tables (wl_gelu_lut; the
  //  same {~msb, low7} offset-binary index as wl_gelu, loaded from the same
  //  lut_we port) and land in the FM buffer already activated -- stage 11
  //  is then a no-op in MAIN. The lookup has its own register stage, so
  //  fused rows lag the engine by 1 cycle; the fz bundle carries its own
  //  row/block/dst so the stage handoff cannot mis-route the last row.
  //  The engine is idle across stage transitions, so fz_v and a live
  //  o_valid are never asserted in the same cycle.
  wire fuse_gelu = (cur_stage == 4'd10);                     // ST_FC1
  //  The table load path is registered once and broadcast: LUT loading
  //  is a pre-run burst (256 entries at a layer boundary, long before the
  //  FC1 reads), never concurrent with a lookup.
  reg        gl_we_q;
  reg [7:0]  gl_addr_q, gl_data_q;
  always @(posedge clk) begin
    gl_we_q   <= gl_lut_we;
    gl_addr_q <= gl_lut_addr;
    gl_data_q <= gl_lut_data;
  end

  reg  [1:0]         fz_v;          // per BANK (two banks in every config)
  reg  [7:0]         fz_g0, fz_g1;
  reg  [5:0]         fz_b0, fz_b1;
  wire [LANES*8-1:0] fz_r0, fz_r1;
  //  GELU tables in block RAM. Lanes
  //  2k/2k+1 of a bank share one true-dual-port RAMB18 (wl_gelu_lut):
  //  {~msb, low7} index, 1-cycle read, common load port.
  genvar fzc, fzk;
  generate
    for (fzc = 0; fzc < 2; fzc = fzc + 1) begin : G_FZC
      for (fzk = 0; fzk < LANES; fzk = fzk + 2) begin : G_FZL
        wire [7:0] qa, qb;
        wl_gelu_lut u_gl (
          .clk(clk), .we(gl_we_q), .waddr(gl_addr_q), .wdata(gl_data_q),
          .code_a(orow2[fzc*2*BP*8 + fzk*8 +: 8]),
          .code_b(orow2[fzc*2*BP*8 + (fzk+1)*8 +: 8]),
          .q_a(qa), .q_b(qb));
        if (fzc == 0) begin : G_C0
          assign fz_r0[fzk*8 +: 16] = {qb, qa};
        end else begin : G_C1
          assign fz_r1[fzk*8 +: 16] = {qb, qa};
        end
      end
    end
  endgenerate

  always @(posedge clk) begin
    if (!rst_n) fz_v <= 2'b00;
    else begin
      fz_v  <= fuse_gelu ? ov2 : 2'b00;
      fz_g0 <= omr2[7:0];                fz_g1 <= omr2[15:8];
      fz_b0 <= oblk2[5:0];               fz_b1 <= oblk2[11:6];
    end
  end
  wire fz_any = |fz_v;

  //  u_buf is ALWAYS the two-bank shape: the banks are the 64-channel
  //  block halves. One FM buffer with regions A (197x768) and B
  //  (197x3072); the residual stream lives in the LN block (u_lnb).
  wl_fmbuf #(.BP(BP), .R(R), .MTOK(MTOK), .D(D), .DFF(DFF),
                .LANES(LANES)) u_buf (
    .clk(clk),
    .fm_req(fm_req), .fm_row(fm_row_w),
    .fm_kblk(fm_kblk_eff), .row_base(row_base), .src_sel(src_sel),
    .fm_slice(fm_slice),
    .o_valid(fz_any ? fz_v : (fuse_gelu ? 2'b00 : ov2)),
    .o_mrow_f(fz_any ? {fz_g1, fz_g0} : omr2),
    .o_block_f(fz_any ? {fz_b1, fz_b0} : oblk2),
    .o_row_f(fz_any ? {fz_r1, fz_r0} : orow2),
    .dst_sel(fz_any ? 2'd2 : dst_sel),
    .ln_wr_en(ln_wr_en), .ln_wr_tok(ln_wr_tok), .ln_wr_sub(ln_wr_sub),
    .ln_wr_row(ln_wr_row),
    .gl_rd_en(gel_valid | lg_rd), .gl_rd_idx(lg_rd ? lg_idx : gel_idx), .gl_rd_row(gl_in_row),
    .gl_wr_en(gl_ov), .gl_wr_idx(gl_wr_idx), .gl_wr_row(gl_out_row),
    //  RES addend: RES1 = Wo output (B slots 12..23), RES2 = FC2 output (A)
    //  the region-A readout borrows this port while the sequencer is paused (res_valid = 0 then)
    .rs_rd_en(res_valid | ya_rd), .rs_src_a(ya_rd ? 1'b1 : res_sel), .rs_b_low(phase_o == 2'd0 && !ya_rd),
    .rs_rd_tok(ya_rd ? y_rd_tok : res_rdtok),
    .rs_rd_sub(ya_rd ? y_rd_sub : res_sub), .res_add_row(res_add_row),
    .cp_rd_en(cap_valid), .cp_rd_isv(cap_is_v), .cp_rd_tok(cap_tok),
    .cp_rd_cg(cap_chgrp), .cp_rd_row(cap_row),
    //  probs are stored RAW (p255); the global FM recenter
    //  yields phat = p255-128 for the MAC, and the +128*colsum(Vhat)
    //  residue is served by wl_vcolsum as the SV-pass prm bias
    .pw_en(pw_en), .pw_bank(pw_bank), .pw_addr(pw_addr), .pw_data(pw_data),
    //  PE GEMM keeps the CLS row; host loads into the FM buffer
    .skip_row0(cur_stage == 4'd14),
    .hl_en(ld_en && ld_dst != 2'd0), .hl_b(ld_dst == 2'd2),
    .hl_tok(ld_tok), .hl_sub(ld_sub), .hl_row(ld_row)
  );
endmodule
