// ============================================================================
//  wl_ctrl.v -- zero-bubble projection controller (reference design,
//  Sec. IV-A). Schedule:
//
//    for block-set b (nblocks):            // output channels, C*2*BP per set
//      for pass p (npass):                 // K, R*BP per pass
//        stream MT rows back-to-back, GAP idle cycles between passes;
//        DURING streaming, pop the weight stream into the INACTIVE bank
//        under the per-stage safety window: stage st's rows are written
//        only in cycles [2BP(st+1), 2BP(st+2)) of the previous pass
//        (the last stage's window spills into the current pass -- safe,
//        its first read is at 2BP(R-1)).
//  LOOP = 1 (weight-loop array) has no gap between passes and starts each
//  stage's writes BP cycles later (see stage_ok and GAP_E below).
//
//  The weight stream must arrive IN SCHEDULE ORDER: for each pass:
//  st = 0..R-1, c = 0..C-1, r = 0..BP-1 -> one row (BP DI8MAC operands + SF)
//  per beat. This is the host-side weight re-organization of the reference
//  design.
//
//  FM is read from a synchronous buffer with FM_LAT cycles of latency: the
//  controller issues fm_req/addr early and aligns all grid-facing flags.
// ============================================================================
`include "vit_wl_params.vh"

module wl_ctrl #(
  parameter BP      = `WL_B,
  parameter R       = `WL_R,
  parameter C       = `WL_C,
  parameter A_W     = `A_W,
  parameter MT      = 2*BP*R,           // rows per pass (padded M; MT=256 deployed)
  parameter GAP     = 2,                // inter-pass FIFO turnaround
  parameter CW      = 6,                // width of npass/nblocks config
  parameter LOOP    = 0,                // 1 = weight-loop array
                                        // (wlcu_column): later per-stage
                                        // preload, no sweep/BP_QUIET, and a
                                        // minimum pass period for the FIFO
  parameter FM_LAT  = 1                 // FM buffer read latency (cycles).
                                        // 1 = registered BRAM read.
                                        // 2 = an extra pipeline register on
                                        // the FM slice.
                                        // 3 = the buffer also registers its
                                        // inputs (wl_fmbuf).
)(
  input  wire                clk,
  input  wire                rst_n,

  // ---- run configuration ----
  input  wire                start,          // pulse: begin a projection
  input  wire [CW-1:0]       npass,          // K / (R*BP)
  input  wire [CW-1:0]       nblocks,        // N / (C*2*BP)
  //  LIVE rows per pass (<= MT). A short row set is not padded to MT: with
  //  MT=256 and m_rows=197 the whole token set streams in ONE pass.
  //  CONSTRAINT: the weight preload needs the pass window to hold
  //  C*R*BP writes starting at cycle 2*BP -- m_rows + GAP >= C*R*BP + 2*BP
  //  (>= 128+32-2=130 at BP=16): callers must floor m_rows at 128.
  //  Tie to MT for fixed-chunk behavior.
  input  wire [$clog2(MT):0] m_rows,
  output reg                 busy,
  output reg                 done,           // pulse when last row emitted time passed

  // ---- FM buffer read (FM_LAT-cycle latency) ----
  output reg                 fm_req,
  output reg  [$clog2(MT)-1:0]      fm_row,  // row index m
  output reg  [CW-1:0]              fm_kblk, // K-block = pass index p
  // ---- weight stream (in schedule order; must be valid when popped) ----
  input  wire                ws_valid,
  output reg                 ws_pop,
  input  wire [BP*A_W-1:0]   ws_a_row,
  input  wire [BP-1:0]       ws_sf_row,
  // ---- current output block-set (for bias mux / requant routing) ----
  output reg  [CW-1:0]       cur_block,      // block-set of the streaming pass
  output reg  [CW-1:0]       out_block,      // block-set of rows now EMERGING

  // ---- grid drive ----
  output reg  [C*R-1:0]      w_we_vec,
  output reg                 w_bank,
  output reg  [$clog2(BP)-1:0] w_row,
  output wire [BP*A_W-1:0]   w_a_row_flat,
  output wire [BP-1:0]       w_sf_row_flat,
  output reg                 fm_valid,       // aligned with FM data arrival
  output reg                 pass_first,
  output reg                 pass_last,
  output reg                 fm_bank
);
  localparam LG2BP = $clog2(2*BP);
  //  LOOP: pass period >= the column's FIFO round trip (wlcu_column TB+3)
  localparam WMIN = BP + 1 + 2*BP*R + 3;
  //  Weight-row counter layout is {stage, column, row}. The column field
  //  exists only when C > 1. CB = column bits; at C=2 ROWB+CB == LG2BP.
  localparam ROWB  = $clog2(BP);
  localparam CB    = (C > 1) ? 1 : 0;
  initial begin
    if (C > 2) begin
      $display("wl_ctrl: C=%0d > 2 -- the {stage,column,row} decode supports C in {1,2}", C);
      $finish;
    end
  end

  assign w_a_row_flat  = ws_a_row;
  assign w_sf_row_flat = ws_sf_row;

  // --------------------------------------------------------------------
  // Pass/row counters. g parity tracked directly (no division).
  // --------------------------------------------------------------------
  reg [CW-1:0]  p_cnt, b_cnt;              // current pass / block-set
  reg           g_par;                     // global pass parity (bank select)
  reg [$clog2(MT+GAP+WMIN)-1:0] m_cnt;     // cycle within pass window
  reg           streaming;

  // prologue weight-load state: npass>0 requires pass 0 preloaded
  reg           prologue;
  reg [$clog2(C*R*BP)-1:0] pro_cnt;
  // post-prologue pause. LOOP = 1: pause_cnt counts to 1 only (no sweep to
  // wait for). LOOP = 0 (weight-stationary array, not part of this
  // repository): that array copies bank 0 into its PE registers with an
  // idle-triggered sweep that needs ~2*BP+6 idle cycles
  reg           pausing;
  reg [7:0]     pause_cnt;
  //  LOOP = 0 only: a gap of >= 2 cycles INSIDE the prologue lets the
  //  idle-triggered sweep fire on a half-loaded bank 0; the complete sweep
  //  then starts only after that one ends (<= 2BP) + idle detect, which the
  //  fixed 2BP+8 pause does not cover. When the prologue saw ANY gap, the
  //  pause is BP_QUIET instead (the same bound the window-boundary hold
  //  uses). A gapless prologue keeps the 2BP+8 pause.
  reg           pro_gap;

  // --------------------------------------------------------------------
  // Weight-preload scheduler: a single armed counter. At cycle 2*BP-1 of
  // each pass window (if a next pass exists) it arms; while armed it fires
  // one write per cycle in schedule order (st, c, r), C*R*BP consecutive
  // cycles, crossing the pass boundary naturally. Stage st's first write
  // lands at m = 2BP + st*C*BP = 2BP(st+1) (C=2) -- exactly the safe point
  // after st's old-bank reads drain; the boundary spill is 2BP-GAP cycles,
  // always ending before the next arm point at 2BP-1.
  // --------------------------------------------------------------------
  reg                       warm;          // scheduler armed
  reg [$clog2(C*R*BP)-1:0]  wcnt;
  reg                       wpar;          // bank being written (armed pass parity)

  // --------------------------------------------------------------------
  // BACK-PRESSURE. Without it m_cnt would advance unconditionally, and a
  // stalling weight stream would let the pass window march past a
  // half-loaded bank: the engine would finish on time with the wrong
  // weights and no error.
  //
  // A gap is physically possible on the deployed system: the block design
  // (vivado/build.tcl) feeds BOTH weight streams from DDR over AXI-DMA
  // (dma_w0 MM2S -> accel/s_w0, dma_w1 -> s_w1), so DDR refresh, HP-port
  // arbitration, or contention with the control and result streams can
  // stall them.
  //
  // The window boundary is the ONE safe stall point: fm_valid is already
  // low there, so holding cannot fake a mid-pass falling edge of fm_valid.
  // The controller holds the boundary until the armed preload has fully
  // landed. LOOP = 0 only: it then waits BP_QUIET idle cycles so that the
  // idle-triggered sweep rebroadcasts the COMPLETE bank (covers an
  // in-flight partial sweep <= 2BP, idle detect, full sweep 2BP, + pad).
  //
  // COST: a stalling supply stretches the window instead of corrupting the
  // result, so the cycle count depends on the gaps of the weight streams.
  // LOOP = 0 also pays the fixed BP_QUIET pause per window on a gapless
  // supply.
  // --------------------------------------------------------------------
  localparam BP_QUIET = 2*(2*BP) + 8;
  reg                        bp_held;      // this window armed a preload
  reg [$clog2(BP_QUIET+1):0] bp_wait;

  // FM_LAT=2 extra flag stage (flags must arrive WITH the data)
  reg                       fmv_d, pf_d, pl_d, fb_d;
  reg                       fmv_d2, pf_d2, pl_d2, fb_d2;   // FM_LAT=3 stage
  //  The token's flags are captured WITH its FM request. With zero-bubble
  //  switching (GAP 0) the pass counter advances on the same edge as the
  //  last token's request, so flags read one cycle later from the live
  //  counter would be the NEXT pass's bank/first/last.
  reg                       rq_pf, rq_pl, rq_fb;
  wire                      pf_now = (p_cnt == 0);
  wire                      pl_now = (p_cnt == npass-1);

  wire [$clog2(R)-1:0]  wr_st = wcnt[$clog2(R*BP*C)-1:ROWB+CB];
  wire                  wr_c  = (CB == 1) ? wcnt[ROWB] : 1'b0;
  wire [$clog2(BP)-1:0] wr_r  = wcnt[$clog2(BP)-1:0];
  //  A stage's preload does not start before that stage's FM wave has
  //  arrived: the write fires only when m_cnt >= 2BP(st+1). The C=2
  //  schedule meets this by construction (first write to stage st at
  //  2BP(st+1)), so the gate is a no-op there. At C=1 the ungated counter
  //  would write stage st from 2BP+st*BP; the gate delays the preload start
  //  by 16*st cycles (still inside the 197-row window: ends at m=143).
  //  LOOP = 0 needs this because a stream gap of >= 2 cycles before the
  //  wave arrives would start the idle-triggered sweep on a half-written
  //  bank.
  //  LOOP = 1: the weight-loop array READS the local weight RAM every
  //  cycle, so stage st's old bank stays live until the previous pass's
  //  last token has crossed it. With a row skew of 2*(BP-1), BP-1 columns
  //  and the 2-cycle read lead, the last read is at
  //  m = 2BP*st + 43 + FM_LAT - GAP. Starting the stage's writes BP later
  //  (2BP(st+1)+BP) clears it.
  wire stage_ok = (m_cnt >= 2*BP*(wr_st + 1) + (LOOP ? BP : 0));
  //  LOOP: block AND column switching are bubble-free (reference design,
  //  Sec. IV): one WLCU computes two sets of weights and FM blocks at the
  //  same time. The weight-loop column needs no inter-pass turnaround, so
  //  the next pass's first token follows the last one directly (GAP 0).
  localparam GAP_E = LOOP ? 0 : GAP;
  //  the window-end hold (preload not landed yet). With GAP 0 the window's
  //  last cycle is also the last ROW's request cycle: that row is requested
  //  ON TIME (the weight-loop needs a pass's tokens contiguous -- a token's
  //  output channel is set by its arrival cycle), then `waiting` blocks any
  //  further request until the hold ends, so the row is requested only
  //  once. With GAP >= 1 the last cycle is past m_rows, so `waiting` never
  //  gates a request there.
  wire hold_now;
  reg  waiting;
  wire [$clog2(MT+GAP+WMIN)-1:0] win_last =
    (LOOP && (m_rows + GAP_E < WMIN)) ? WMIN - 1 : m_rows + GAP_E - 1;
  assign hold_now = (m_cnt == win_last) && bp_held
                    && (warm || (!LOOP && bp_wait != BP_QUIET));
  wire fire_wr = warm && ws_valid && stage_ok;
  wire have_next = !((p_cnt == npass-1) && (b_cnt == nblocks-1));

  integer i;
  always @(posedge clk) begin
    if (!rst_n) begin
      busy <= 0; done <= 0; streaming <= 0; prologue <= 0; pausing <= 0; pause_cnt <= 0;
      pro_gap <= 0;
      p_cnt <= 0; b_cnt <= 0; g_par <= 0; m_cnt <= 0;
      pro_cnt <= 0; warm <= 0; wcnt <= 0; wpar <= 0; bp_held <= 0; bp_wait <= 0;
      fm_req <= 0; fm_row <= 0; fm_kblk <= 0; cur_block <= 0; out_block <= 0;
      w_we_vec <= 0; w_bank <= 0; w_row <= 0; ws_pop <= 0;
      fm_valid <= 0; pass_first <= 0; pass_last <= 0; fm_bank <= 0;
      //  The FM_LAT flag-pipe stages are reset too, so fm_valid/pass_* are
      //  known on the first post-reset edge.
      fmv_d <= 0; pf_d <= 0; pl_d <= 0; fb_d <= 0;
      fmv_d2 <= 0; pf_d2 <= 0; pl_d2 <= 0; fb_d2 <= 0;
      rq_pf <= 0; rq_pl <= 0; rq_fb <= 0; waiting <= 0;
    end else begin
      done <= 0;
      ws_pop <= 0;
      w_we_vec <= 0;
      fm_req <= 0;
      // default: fm_valid + flags align with the FM data arrival, FM_LAT
      // cycles after fm_req (1 = registered BRAM read)
      if (FM_LAT == 1) begin
        fm_valid   <= fm_req;
        pass_first <= rq_pf;
        pass_last  <= rq_pl;
        fm_bank    <= rq_fb;
      end else if (FM_LAT == 2) begin
        fmv_d <= fm_req;  pf_d <= rq_pf;  pl_d <= rq_pl;  fb_d <= rq_fb;
        fm_valid <= fmv_d; pass_first <= pf_d; pass_last <= pl_d;
        fm_bank <= fb_d;
      end else begin
        //  FM_LAT=3 -- the feature buffer registers its inputs (wl_fmbuf),
        //  so the slice arrives one cycle later: fmbuf 2 + fm_slice_q 1.
        fmv_d  <= fm_req;  pf_d  <= rq_pf;  pl_d  <= rq_pl;  fb_d  <= rq_fb;
        fmv_d2 <= fmv_d;   pf_d2 <= pf_d;   pl_d2 <= pl_d;   fb_d2 <= fb_d;
        fm_valid <= fmv_d2; pass_first <= pf_d2; pass_last <= pl_d2;
        fm_bank <= fb_d2;
      end

      if (start && !busy) begin
        busy <= 1; prologue <= 1; pro_cnt <= 0; pro_gap <= 0;
        p_cnt <= 0; b_cnt <= 0; g_par <= 0; m_cnt <= 0;
        warm <= 0; wcnt <= 0; wpar <= 1; bp_held <= 0; bp_wait <= 0;
        cur_block <= 0;
      end else if (prologue) begin
        // ---- preload pass 0 weights into bank 0 (one row/cycle) ----
        if (ws_valid) begin
          // pro_cnt = c*(R*BP) + st*BP + r  (any fixed order works here;
          // use schedule order st,c,r for stream consistency)
          w_we_vec <= 1 << ({1'b0, (CB == 1) ? pro_cnt[ROWB] : 1'b0} * R
                            + pro_cnt[$clog2(C*R*BP)-1:ROWB+CB]);
          w_bank   <= 1'b0;
          w_row    <= pro_cnt[$clog2(BP)-1:0];
          ws_pop   <= 1;
          if (pro_cnt == C*R*BP-1) begin
            prologue <= 0; pausing <= 1; pause_cnt <= 0;
          end
          pro_cnt <= pro_cnt + 1'b1;
        end else if (pro_cnt != 0) begin
          pro_gap <= 1;                 // gap AFTER the first prologue write
        end                             // (a sweep needs pend: gaps before
                                        //  any write cannot fire one)
      end else if (pausing) begin
        //  LOOP: no PE-register sweep to wait for
        if (pause_cnt == (LOOP ? 1 : pro_gap ? BP_QUIET : 2*BP + 8)) begin
          pausing <= 0; streaming <= 1; m_cnt <= 0;
        end else pause_cnt <= pause_cnt + 1'b1;
      end else if (streaming) begin
        // ---- FM request pipeline (FM_LAT cycles ahead of fm_valid) ----
        if (m_cnt < m_rows && !waiting) begin
          fm_req  <= 1;
          fm_row  <= m_cnt[$clog2(MT)-1:0];
          fm_kblk <= p_cnt;
          rq_pf   <= pf_now;
          rq_pl   <= pl_now;
          rq_fb   <= g_par;
        end
        // (flags for the data cycle are registered in the FM_LAT block above)

        // ---- weight preload of the next pass (armed continuous counter) ----
        if (fire_wr) begin
          w_we_vec <= 1 << ({1'b0, wr_c} * R + wr_st);
          w_bank   <= wpar;
          w_row    <= wr_r;
          ws_pop   <= 1;
          if (wcnt == R*BP*C-1) begin
            warm <= 0; wcnt <= 0;
          end else wcnt <= wcnt + 1'b1;
        end
        // arm at cycle 2BP-1 so the first write fires at m = 2BP
        if (m_cnt == 2*BP-1 && have_next) begin
          warm <= 1; wcnt <= 0; wpar <= ~g_par; bp_held <= 1;
        end

        // ---- pass window advance (held while the preload is behind) ----
        if (m_cnt == win_last) begin
          //  LOOP: no rebroadcast sweep -> hold only until the preload lands
          if (hold_now) begin
            waiting <= 1'b1;
            // hold: fm_valid is low here, writes keep landing via fire_wr;
            // once warm clears, wait BP_QUIET for the rebroadcast sweep
            if (!warm) bp_wait <= bp_wait + 1'b1;
            else       bp_wait <= 0;
          end else begin
            bp_held <= 0; bp_wait <= 0; waiting <= 1'b0;
            m_cnt <= 0;
            g_par <= ~g_par;
            if (p_cnt == npass-1) begin
              p_cnt <= 0;
              cur_block <= b_cnt + 1'b1;
              if (b_cnt == nblocks-1) begin
                streaming <= 0; busy <= 0; done <= 1;
              end else b_cnt <= b_cnt + 1'b1;
            end else p_cnt <= p_cnt + 1'b1;
          end
        end else begin
          m_cnt <= m_cnt + 1'b1;
        end
      end

      // out_block: block-set of rows emerging now (tail latency 2BP*R after
      // entry; with MT = 2BP*R the emerging rows belong to the PREVIOUS pass's
      // block for the first rows of a new block -- track with a delayed copy)
      out_block <= cur_block;   // refined by the collector using out_valid order
    end
  end
endmodule
