// ============================================================================
//  wl_sequencer.v -- layer and stage state machine of the accelerator.
//
//  The main matrix FSM. It owns the per-layer schedule, the row-chunk loop,
//  the loading of the requantization parameters and the engine handshake.
//  The co-processors (LayerNorm, softmax, GELU, K/V capture, residual) are
//  driven through go-pulse and busy-flag ports.
//
//  Engine below it: wl_proj_engine (2048 DSP, MAXBLK=48 for ViT-B), with
//  wl_ctrl providing zero-bubble execution inside each GEMM. This module
//  never touches the datapath.
//
//  Nothing is hardwired to a shape: every npass/nblocks is derived from
//  (K, RBP) and every beat count from m_cur.
//
//  Token merge: m_cur holds the live token count. Layers <= merge_after run
//  MTOK tokens; later layers run MTOK_M (197 -> 99 for ViT-B).
//  merge_after = MERGE_OFF: no merge.
// ============================================================================
`include "vit_wl_params.vh"

module wl_sequencer #(
  parameter BP      = `WL_B,          // 16
  parameter R       = `WL_R,          // 4
  parameter C       = `WL_C,          // 2
  parameter MT      = 2*BP*R,         // 128 FM rows per engine run
  parameter MTOK    = `VIT_TOKENS,    // 197
  parameter D       = `VIT_D,         // 768
  parameter D_ATTN  = `VIT_D_ATTN,    // 768
  parameter DFF     = `VIT_DFF,       // 3072
  parameter HEADS   = `VIT_HEADS,     // 12
  parameter DH      = D_ATTN/HEADS,   // 64
  parameter NLAYERS = 12,
  parameter MTOK_M  = 1 + (MTOK-1)/2, // merged token count: 197 -> 99
  parameter MAXBLK  = 48,
  parameter NSMX    = 4,              // unused
  parameter PE_K    = `VIT_PE_K,      // patch-embedding input width K (768)
  parameter EH      = `VIT_EH         // expert hidden width (MoE layers)
)(
  input  wire        clk,
  input  wire        rst_n,

  input  wire        start,           // pulse: run one inference
  input  wire [3:0]  merge_after,     // merge after this block; MERGE_OFF = none
  output reg         busy,
  output reg         done,

  // ---- engine (wl_proj_engine) ----
  output reg         e_start,
  output reg  [6:0]  e_npass,       // 7 b: C=1 has NB_FC1 = 96 blocks
  output reg  [6:0]  e_nblocks,
  //  live rows per pass: the whole token set in ONE pass (MT=256 holds
  //  197). Floored at 128 so the weight-preload window always fits
  //  (wl_ctrl constraint); merged 99 streams 128 with 29 dead rows.
  output wire [8:0]  e_mrows,
  input  wire        e_busy,
  input  wire        e_done,

  // ---- requant param port ----
  output reg         prm_we,
  output reg  [$clog2(MAXBLK*C)-1:0] prm_addr,
  output reg  [2:0]  prm_sel,         // which GEMM's constants to source
  output reg  [6:0]  prm_blk,         // block index within that GEMM (7 b: C=1)

  // ---- row-chunk / stage context published to the datapath muxes ----
  output reg  [1:0]  cur_stage_kind,  // 0=proj 1=QKt 2=SV 3=none
  output reg  [3:0]  cur_stage,
  output reg  [3:0]  cur_layer,
  output reg  [3:0]  cur_head,
  output reg  [7:0]  row_base,        // global row of chunk-local row 0
  output reg  [8:0]  m_cur,           // live token count (197 or 99)

  // ---- co-processors: go pulse out, busy level in ----
  output reg         ln_go,           // LayerNorm token pass
  input  wire        ln_busy,
  output reg         ln_sel,          // 0 = LN1, 1 = LN2
  output reg         smx_go,          // softmax unit, head = cur_head
  output reg         smx_clear,       // pulse: new layer's attention begins
  output wire [3:0]  sv_head,         // SV frontier (next SV head)
  input  wire        smx_busy,
  input  wire [4:0]  smx_ready,       // heads retired (gate for SV)
  output reg         gel_go,          // GELU row streamer
  input  wire        gel_busy,
  output reg         cap_go,          // K/V plane capture
  output reg         cap_sel_v,
  input  wire        cap_busy,
  output reg         srv_go,          // K/V plane serve (feeds weights)
  output reg         srv_sel_v,
  //  K/V head handshake. rf_req pulses when SV(h) retires and rf_req_head
  //  names head h+2 (no pulse for the last two heads). kv_head_ok gates
  //  S_SRV: srv_go fires in S_SRV, before the S_SMXW gates, so the gate
  //  sits there and not at engine start.
  output reg         rf_req,
  output reg  [3:0]  rf_req_head,
  input  wire        kv_head_ok,
  input  wire        srv_busy,
  input  wire        kv_full,         // this run's serve fully buffered
  //  system-build gates (tie 1 in bare-metal sims): prm_ready = the stage's
  //  constants have landed in the provider RAM before S_PRM reads it;
  //  ws_ok = the weight FIFO holds enough rows to start a projection run
  input  wire        prm_ready,
  input  wire        ws_ok,
  output reg         res_go,          // residual rescale
  output reg         res_sel,         // 0 = res1, 1 = res2
  output wire        res_merge,       // this RES2 pair-merges tokens
                                      // (latched by RES/top at res_go)
  input  wire        res_busy,
  input  wire [8:0]  res_tok,         // tokens produced (LN overlap gate)
  //  Front and back stages (reference design, Table IV, rows "Patch
  //  Embedding" / "Classifier"). run_front: patch embedding GEMM (ST_PE) +
  //  front residual (embed + pos -> layer-0 input, the RES stage in phase 0)
  //  before layer 0. run_back: final LayerNorm (the LN stage in phase 2) +
  //  classifier GEMM (ST_HEAD) after layer 11. Both 0 = the 12 encoder
  //  layers only.
  input  wire        run_front,
  input  wire        run_back,
  output reg  [1:0]  phase,           // 0 front, 1 encoder layers, 2 back
  //  M3ViT mixture-of-experts (MoE) layers. moe_mask[l] = 1: layer l is a MoE layer. After its LN2 the
  //  sequencer pauses (x_pause = 1, busy stays 1): the PS reads the LN2 rows (region A), computes gate / top-2, and
  //  for each active expert loads its rows into A rows 0..n-1 + its constants and pulses x_go with x_n = n: the
  //  sequencer runs FC1 (GELU fused) and FC2 with m_cur = n and pauses again (outputs in A rows 0..n-1). x_resume
  //  restores m_cur and continues at RES2 (the PS has loaded the combined rows into A = the FC2-output position).
  //  moe_mask = 0: the sequencer never pauses.
  input  wire [11:0] moe_mask,
  input  wire        x_go,
  input  wire [8:0]  x_n,
  input  wire        x_resume,
  output reg         x_pause
);
  localparam MERGE_OFF = 4'd15;
  localparam RBP  = R*BP;             // 64 = K-block
  localparam NBLK = 2*BP*C;           // 64 = N-block

  // ---- derived per-GEMM configs (never hardwired) -------------------------
  localparam integer NP_QKV = (D       + RBP-1)/RBP;   // 12
  localparam integer NB_QKV = (D_ATTN  + NBLK-1)/NBLK; // 12
  localparam integer NP_QKT = (DH      + RBP-1)/RBP;   // 1
  localparam integer NP_WO  = (D_ATTN  + RBP-1)/RBP;   // 12
  localparam integer NB_WO  = (D       + NBLK-1)/NBLK; // 12
  localparam integer NP_FC1 = (D       + RBP-1)/RBP;   // 12
  localparam integer NB_FC1 = (DFF     + NBLK-1)/NBLK; // 48
  localparam integer NP_FC2 = (DFF     + RBP-1)/RBP;   // 48
  localparam integer NB_FC2 = (D       + NBLK-1)/NBLK; // 12
  localparam integer NB_SV  = (DH      + NBLK-1)/NBLK; // 1
  //  Patch embedding: K passes and route. With PE_K = D (ViT-B) NP_PE = NP_QKV and PE_IN_B = 0.
  localparam integer NP_PE  = (PE_K    + RBP-1)/RBP;   // 12
  localparam         PE_IN_B = (PE_K > D);            // pixels in region B, PE output in region A
  //  expert FFN shape (FC1 D -> EH, FC2 EH -> D); used while xmode = 1
  localparam integer NB_EX1 = (EH      + NBLK-1)/NBLK; // 6 (M3ViT 384)
  localparam integer NP_EX2 = (EH      + RBP-1)/RBP;   // 6
  reg        xmode;                                    // running an expert FFN
  reg  [8:0] m_sav;                                    // m_cur of the paused layer

  // Attention configs depend on the LIVE token count, so they are wires.
  wire [5:0] nb_qkt = (m_cur + NBLK-1)/NBLK;   // 197->4, 99->2
  wire [5:0] np_sv  = (m_cur + RBP -1)/RBP;    // 197->4, 99->2
  wire [7:0] nchunk = (m_cur + MT  -1)/MT;     // 197->2, 99->1

  // Elaboration guards.
  initial begin
    if (NP_FC2 > 127 || NB_FC1 > 127) begin
      $display("wl_sequencer: pass/block count exceeds the engine's 7-bit port");
      $finish;
    end
    if (NB_FC1 > MAXBLK) begin
      $display("wl_sequencer: NB_FC1=%0d > MAXBLK=%0d -> requant param RAM aliases",
               NB_FC1, MAXBLK);
      $finish;
    end
  end

  // ---- stage encoding ----------------------------------------------------
  localparam ST_LN1=0, ST_Q=1, ST_K=2, ST_V=3, ST_CAPW=4, ST_QKT=5,
             ST_SV=6, ST_WO=7, ST_RES1=8, ST_LN2=9, ST_FC1=10,
             ST_GELU=11, ST_FC2=12, ST_RES2=13, ST_LAST=13,
             ST_PE=14, ST_HEAD=15;                // front / back GEMMs
  localparam integer NCLS    = 1000;                // ImageNet classes
  localparam integer NB_HEAD = (NCLS + NBLK-1)/NBLK; // 16 (1024, padded)


  //  STAGE ORDER (reference design, Fig. 11): K, V, Q -- the PS re-organizes K
  //  while V and Q compute, and V while Q computes. The stage IDs are not in
  //  walk order (prm regions, routes and blob tags key on the IDs). The walk:
  //  LN1 -> K -> V -> CAPW (V capture) -> Q -> QKt/SV ... -> RES2.
  function [3:0] next_stage; input [3:0] st;
    case (st)
      ST_LN1:  next_stage = ST_K;
      ST_K:    next_stage = ST_V;
      ST_V:    next_stage = ST_CAPW;
      ST_CAPW: next_stage = ST_Q;
      ST_Q:    next_stage = ST_QKT;
      default: next_stage = st + 4'd1;
    endcase
  endfunction
  // ---- FSM ---------------------------------------------------------------
  localparam S_IDLE=0, S_STAGE=1, S_PRM=2, S_ESTART=3, S_EWAIT=4, S_EDRAIN=5,
             S_LNW=6, S_SRV=7, S_SMXW=8, S_GELW=9, S_CAPW=10, S_NEXT=11,
             S_ENDW=12, S_RSW=13, S_XPAUSE=14;       // MoE pause
  reg [3:0] state;
  reg [7:0] chunk;
  reg [7:0] prm_cnt;
  reg [9:0] drain;
  //  head pointers: qh = next QKt head, vh = next SV head. The heads run in
  //  series: QKt(h) -> softmax(h) -> SV(h) -> QKt(h+1). sv_head publishes vh.
  reg [3:0] qh, vh;
  reg [3:0] nq, nv;                    // combinational temps (blocking)
  //  Co-processor handshakes need a settle window: `go` is a pulse and
  //  `busy` rises the cycle after it, so a !busy test in the first cycles
  //  reads the idle value. wcnt counts the wait cycles.
  reg [3:0] wcnt;
  localparam DRAIN_ENG = 2*BP*R + 2*BP + 40;   // drain count after e_done

  // per-stage engine config (combinational decode of cur_stage)
  reg [6:0] cfg_np, cfg_nb;
  reg [7:0] cfg_prm;          // requant slices to load (C per block = one per
                              // 32-lane group), 0 = none
  reg       cfg_is_gemm;
  always @* begin
    cfg_np = 0; cfg_nb = 0; cfg_prm = 0; cfg_is_gemm = 1'b1;
    case (cur_stage)
      ST_Q, ST_K, ST_V: begin cfg_np = NP_QKV[6:0]; cfg_nb = NB_QKV[6:0];
                              cfg_prm = C*NB_QKV; end
      ST_QKT:  begin cfg_np = NP_QKT[6:0]; cfg_nb = {1'b0, nb_qkt}; cfg_prm = 0; end
      ST_SV:   begin cfg_np = {1'b0, np_sv}; cfg_nb = NB_SV[6:0];  cfg_prm = 4; end
      ST_WO:   begin cfg_np = NP_WO[6:0];  cfg_nb = NB_WO[6:0];  cfg_prm = C*NB_WO; end
      ST_FC1:  begin cfg_np = NP_FC1[6:0]; cfg_nb = xmode ? NB_EX1[6:0] : NB_FC1[6:0];
                     cfg_prm = xmode ? C*NB_EX1 : C*NB_FC1; end      // expert FC1 D -> EH
      ST_FC2:  begin cfg_np = xmode ? NP_EX2[6:0] : NP_FC2[6:0]; cfg_nb = NB_FC2[6:0];
                     cfg_prm = C*NB_FC2; end                          // expert FC2 EH -> D
      //  patch embedding = 768 (3x16x16) -> D (the QKV shape when D = 768);
      //  classifier = D -> 1000 (16 blocks), one token used
      ST_PE:   begin cfg_np = NP_PE[6:0];  cfg_nb = NB_QKV[6:0]; cfg_prm = C*NB_QKV; end   // K = PE_K
      ST_HEAD: begin cfg_np = NP_QKV[6:0]; cfg_nb = NB_HEAD;      cfg_prm = C*NB_HEAD; end
      default: cfg_is_gemm = 1'b0;         // LN / SMX / GELU / RES / CAP
    endcase
  end

  wire is_head_stage = (cur_stage == ST_QKT) || (cur_stage == ST_SV);
  assign sv_head = vh;
  wire [8:0] mr_floor = (m_cur < 9'd128) ? 9'd128 : m_cur;
  //  QKt needs no row padding: the scores are collected 8-bit, per row.
  //  The classifier runs on the CLS token only: one vector-matrix product
  //  (reference design, Table IV). m_rows = 1 is legal with the weight-loop
  //  controller: wl_ctrl LOOP=1 stretches the pass to WMIN (148 cycles) for
  //  the 128-row weight preload. The 128-row floor stays for every other
  //  stage and for the weight-stationary array (WL_NO_LOOP).
`ifdef WL_NO_LOOP
  assign e_mrows = mr_floor;
`else
  assign e_mrows = (cur_stage == ST_HEAD) ? 9'd1 : mr_floor;
`endif
  //  the token merge happens inside the merge layer's RES2; m_cur drops at
  //  the following S_NEXT, so downstream state sees 99 tokens
  assign res_merge = (cur_stage == ST_RES2) && (merge_after != MERGE_OFF)
                     && (cur_layer == merge_after);
  wire last_chunk    = (chunk + 1 >= nchunk);
  wire last_head     = (cur_head + 1 >= HEADS);
  wire last_layer    = (cur_layer + 1 >= NLAYERS);

  always @(posedge clk) begin
    if (!rst_n) begin
      state <= S_IDLE; busy <= 0; done <= 0;
      e_start <= 0; e_npass <= 0; e_nblocks <= 0;
      prm_we <= 0; prm_addr <= 0; prm_sel <= 0; prm_blk <= 0; prm_cnt <= 0;
      cur_stage <= 0; cur_layer <= 0; cur_head <= 0; chunk <= 0; wcnt <= 0;
      phase <= 2'd1;
      qh <= 0; vh <= 0; rf_req <= 0; rf_req_head <= 0;
      row_base <= 0; cur_stage_kind <= 3; m_cur <= MTOK[8:0]; drain <= 0;
      ln_go <= 0; ln_sel <= 0; smx_go <= 0; gel_go <= 0;
      cap_go <= 0; cap_sel_v <= 0; srv_go <= 0; srv_sel_v <= 0;
      res_go <= 0; res_sel <= 0;
      xmode <= 0; x_pause <= 0; m_sav <= MTOK[8:0];
    end else begin
      // all GO signals are single-beat pulses
      e_start <= 0; prm_we <= 0; ln_go <= 0; smx_go <= 0; gel_go <= 0;
      rf_req <= 0;
      cap_go <= 0; srv_go <= 0; res_go <= 0; done <= 0; smx_clear <= 0;

      case (state)
        // ------------------------------------------------------------
        S_IDLE: if (start) begin
          busy <= 1; cur_layer <= 0; cur_head <= 0;
          phase     <= run_front ? 2'd0 : 2'd1;
          cur_stage <= run_front ? ST_PE : ST_LN1;
          chunk <= 0; row_base <= 0; m_cur <= MTOK[8:0];
          state <= S_STAGE;
        end

        // ---- dispatch the current stage ----------------------------
        S_STAGE: begin
          chunk <= 0; row_base <= 0;
          case (cur_stage)
            ST_LN1, ST_LN2: begin
              ln_sel <= (cur_stage == ST_LN2);
              wcnt   <= 0;
              state  <= S_LNW;                 // wait for the LayerNorm pass
            end
            //  The K capture is throttled by kvo_tready (256b->2x128b gearbox: one core beat per
            //  3 cycles) and can still run when the V GEMM is short; cap_go is ignored while
            //  cap_busy, so the V go waits for the K capture.
            ST_CAPW: if (!cap_busy) begin
              cap_go <= 1; cap_sel_v <= 1;     // V plane (K fired at K's drain)
              wcnt   <= 0;
              state  <= S_CAPW;
            end
            //  GELU is fused into the FC1 output capture (per-lane LUT in
            //  wl_accel_core's fz pipe): region B already holds activated
            //  values when FC1's drain completes, so this stage is a no-op.
            //  The stage number stays in the walk (blob stage tags and the
            //  system dispatcher key on stage indices). The wl_gelu unit
            //  is not launched.
            ST_GELU: state <= S_NEXT;
            ST_RES1, ST_RES2: begin
              res_go  <= 1; res_sel <= (cur_stage == ST_RES2) || (PE_IN_B && phase == 2'd0);   // PE_IN_B: the front addend is in A
              wcnt    <= 0;
              //  Both residual passes retire before the next stage (S_RSW).
              //  RES2: S_NEXT advances cur_layer, which switches every
              //  per-layer provider (res consts, zps, PTF alphas), so the
              //  pass has to end first. RES1: the residual buffer is one
              //  copy inside the LN block, updated in place, so LN2 does
              //  not read it while RES1 still reads the previous values.
              state   <= S_RSW;
            end
            default: begin                     // a GEMM stage
              cur_stage_kind <= (cur_stage == ST_QKT) ? 2'd1 :
                                (cur_stage == ST_SV)  ? 2'd2 : 2'd0;
              //  smx_ready accumulates in the softmax unit; a new layer's
              //  attention starts it at 0 (smx_clear), otherwise the gates
              //  stay open against the previous layer's count.
              //  cur_head==0 here happens exactly once per layer (later
              //  heads re-enter via ST_SV -> ST_QKT).
              if (cur_stage == ST_QKT && cur_head == 0) begin
                smx_clear <= 1;
                qh <= 0; vh <= 0;      // attention entry: reset head pointers
              end
              prm_cnt <= 0;
              //  prm_ready: stay here until the stage's constants have
              //  landed (system: DMA'd blob -> provider LUTRAM). SV's ctx
              //  constants come from the lcon scalars, always ready.
              if (cfg_prm == 0 || is_head_stage || prm_ready)
                state <= (cfg_prm != 0) ? S_PRM :
                         is_head_stage  ? S_SRV : S_ESTART;
            end
          endcase
        end

        // ---- requant params: one slice per beat --------------------
        S_PRM: begin
          prm_we   <= 1;
          prm_addr <= prm_cnt[$clog2(MAXBLK*C)-1:0];
          prm_blk  <= (C == 1) ? prm_cnt[6:0] : {1'b0, prm_cnt[6:1]};  // slice / C
          prm_sel  <= cur_stage[2:0];
          prm_cnt  <= prm_cnt + 1;
          if (prm_cnt + 1 == cfg_prm)
            state <= is_head_stage ? S_SRV : S_ESTART;
        end

        // ---- K/V serve: this head's plane becomes the weight stream --
        //  One serve is one engine run's weight stream, so every chunk
        //  serves again (the chunk loop in S_EDRAIN routes back here, not
        //  to S_ESTART). A new serve waits for the previous one (!srv_busy)
        //  and for kv_head_ok.
        S_SRV: if (!srv_busy && kv_head_ok) begin
          srv_go    <= 1;
          srv_sel_v <= (cur_stage == ST_SV);
          wcnt      <= 0;
          state     <= S_SMXW;
        end

        // ---- attention gates ---------------------------------------
        //  Softmax is slower than a QKt/SV GEMM, so the engine waits:
        //    QKt head h : softmax has retired head h-2 -> smx_ready + 2 > head
        //                 (heads 0 and 1 pass at once)
        //    SV  head h : its softmax is done -> smx_ready > head
        //  kv_full: the run starts only when its weight rows are buffered.
        //  wcnt >= 2: settle window after srv_go.
        S_SMXW: begin
          if (wcnt != 4'hF) wcnt <= wcnt + 1;
          if (wcnt >= 2 && kv_full &&
              ((cur_stage == ST_QKT && (cur_head < 2 || smx_ready + 2 > cur_head)) ||
               (cur_stage == ST_SV  && smx_ready > cur_head)))
            state <= S_ESTART;
        end

        // ---- launch one row-chunk ----------------------------------
        //  ws_ok: a projection run starts only when the weight FIFO holds
        //  enough rows (jitter headroom). Attention runs are gated by
        //  kv_full in S_SMXW instead.
        S_ESTART: if (is_head_stage || ws_ok) begin
          e_npass   <= cfg_np;
          e_nblocks <= cfg_nb;
          e_start   <= 1;
          drain     <= 0;
          state     <= S_EWAIT;
        end

        S_EWAIT: if (e_done) begin
          // engine run finished: drain its outputs
          state <= S_EDRAIN;
        end

        S_EDRAIN: begin
          drain <= drain + 1;
          if (drain == DRAIN_ENG) begin
            //  QKt(h) hands its head to the softmax unit after the drain,
            //  so every 8-bit score has left the quantizer and landed in
            //  the score buffer before the first fetch. Once per head: on
            //  the last chunk only.
            if (cur_stage == ST_QKT && last_chunk) smx_go <= 1;
            // K plane capture overlaps the V GEMM
            if (cur_stage == ST_K) begin cap_go <= 1; cap_sel_v <= 0; end
            if (!last_chunk) begin
              chunk    <= chunk + 1;
              row_base <= row_base + MT;
              // head stages must RE-SERVE the K/V stream for the next chunk
              state    <= is_head_stage ? S_SRV : S_ESTART;
            end else if (is_head_stage) begin
              //  Head scheduler. nq/nv = QKt / SV heads completed after
              //  this run. The next dispatch is QKt while nq <= nv, else
              //  SV; attention ends when all SV heads have retired.
              nq = qh + ((cur_stage == ST_QKT) ? 4'd1 : 4'd0);
              nv = vh + ((cur_stage == ST_SV)  ? 4'd1 : 4'd0);
              qh <= nq;
              vh <= nv;
              //  SV(h) has retired: request head h+2 through rf_req (not
              //  for the last two heads).
              if (cur_stage == ST_SV && ({1'b0,cur_head} + 5'd2) < HEADS[4:0]) begin
                rf_req      <= 1;
                rf_req_head <= cur_head + 4'd2;
              end
              chunk <= 0; row_base <= 0;
              if (nv == HEADS[3:0]) begin
                cur_head <= 0;
                state    <= S_NEXT;            // last SV -> ST_WO
              end else if (nq < HEADS[3:0] && nq <= nv) begin
                //  strictly serial (reference design, Fig. 11):
                //  QKt(h) -> softmax(h) -> SV(h) -> QKt(h+1). There is one
                //  score buffer, so QKt(h+1) waits for SV(h).
                cur_stage <= ST_QKT;
                cur_head  <= nq;               // next QKt head index
                state     <= S_STAGE;
              end else begin
                cur_stage <= ST_SV;
                cur_head  <= nv;               // next SV head index
                state     <= S_STAGE;
              end
            end else begin
              cur_head <= 0;
              state    <= S_NEXT;
            end
          end
        end

        // ---- co-processor rendezvous -------------------------------
        //  Issue the go pulse, THEN wait for the unit to raise and drop busy.
        //  wcnt 0 -> pulse, 1..2 -> settle, >=3 -> the !busy test is meaningful.
        S_LNW: begin
          if (wcnt != 4'hF) wcnt <= wcnt + 1;
          if (wcnt == 0) ln_go <= 1;
          if (wcnt >= 3 && !ln_busy) state <= S_NEXT;
        end
        S_GELW: begin
          if (wcnt != 4'hF) wcnt <= wcnt + 1;
          if (wcnt >= 3 && !gel_busy) state <= S_NEXT;
        end
        S_CAPW: begin
          if (wcnt != 4'hF) wcnt <= wcnt + 1;
          if (wcnt >= 3 && !cap_busy) state <= S_NEXT;
        end

        // ---- advance stage / layer ---------------------------------
        S_NEXT: begin
          cur_stage_kind <= 3;
          if (phase == 2'd0) begin
            //  front: PE -> RES (embed + pos) -> layer 0
            if (cur_stage == ST_PE) cur_stage <= ST_RES1;
            else begin phase <= 2'd1; cur_stage <= ST_LN1; end
            state <= S_STAGE;
          end else if (phase == 2'd2) begin
            //  back: final LN -> classifier -> done
            if (cur_stage == ST_LN2) begin cur_stage <= ST_HEAD; state <= S_STAGE; end
            else state <= S_ENDW;
          end else if ((cur_stage == ST_LN2 && moe_mask[cur_layer]) || (xmode && cur_stage == ST_FC2)) begin
            //  MoE layer: pause after LN2 (PS gates) and after every expert FFN (PS reads its rows)
            if (!xmode) m_sav <= m_cur;
            x_pause <= 1'b1;
            state   <= S_XPAUSE;
          end else if (cur_stage != ST_LAST) begin
            cur_stage <= next_stage(cur_stage);
            state     <= S_STAGE;
          end else if (!last_layer) begin
            // token count drops after the merge layer
            if (merge_after != MERGE_OFF && cur_layer == merge_after)
              m_cur <= MTOK_M[8:0];
            cur_layer <= cur_layer + 1;
            cur_stage <= ST_LN1;
            state     <= S_STAGE;
          end else if (run_back) begin
            phase <= 2'd2; cur_stage <= ST_LN2; state <= S_STAGE;
          end else begin
            state <= S_ENDW;                   // final residual must drain
          end
        end

        //  RES1 / RES2 retire: settle (res_busy rises after res_go), then wait.
        S_RSW: begin
          if (wcnt != 4'hF) wcnt <= wcnt + 1;
          if (wcnt >= 3 && !res_busy) state <= S_NEXT;
        end

        //  MoE pause. x_go: run one expert FFN on the x_n rows the PS loaded into A (FC1 -> GELU -> FC2).
        //  x_resume: back to the layer's token count, continue at RES2 (A = the PS-combined MoE output).
        S_XPAUSE: begin
          if (x_go) begin
            x_pause <= 1'b0; xmode <= 1'b1; m_cur <= x_n;
            cur_stage <= ST_FC1; state <= S_STAGE;
          end else if (x_resume) begin
            x_pause <= 1'b0; xmode <= 1'b0; m_cur <= m_sav;
            cur_stage <= ST_RES2; state <= S_STAGE;
          end
        end

        S_ENDW: if (!res_busy) begin
          busy <= 0; done <= 1; state <= S_IDLE;
        end
      endcase
    end
  end
endmodule
