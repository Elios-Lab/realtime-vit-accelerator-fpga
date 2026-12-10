// ============================================================================
//  wl_seq_coproc.v -- the concurrent co-processor streamers of the sequencer.
//
//  They run alongside the matrix FSM, so the schedule overlaps instead of
//  running in series:
//
//    RES  residual rescale     -> publishes res_tok, the tokens completed
//    GEL  GELU row streamer    -> streams FC1 rows through wl_gelu
//    CAP  K/V plane capture    -> the K plane streams during the V GEMM
//
//  The softmax unit (wl_softmax) sequences itself and runs between QKt(h)
//  and SV(h) (reference design, Fig. 11).
//
//  Every beat count is derived from the live token count `m_cur`, so the
//  merged operating point (197 -> 99 tokens after the merge layer) needs no
//  second code path.
//
//  NSMX is kept as an unused parameter so that instantiations elaborate.
// ============================================================================
`include "vit_wl_params.vh"

module wl_seq_coproc #(
  parameter BP     = `WL_B,           // 16
  parameter D      = `VIT_D,          // 768
  parameter D_ATTN = `VIT_D_ATTN,     // 768
  parameter DFF    = `VIT_DFF,        // 3072
  parameter HEADS  = `VIT_HEADS,      // 12
  parameter LANES  = 32,              // nonlinear-unit lane width
  parameter RLANES = 4*BP,            // 64 (unused: RES beats are LANES wide)
  parameter NSMX   = 4                // unused
)(
  input  wire        clk,
  input  wire        rst_n,
  input  wire [8:0]  m_cur,           // live token count (197 or 99)

  // ---------------- RES: residual rescale ----------------
  input  wire        res_go,
  input  wire        res_sel,         // 0 = res1 (x+attn), 1 = res2 (res1+ffn)
  input  wire        res_merge,       // latched at go: pair-merge iteration
  output reg         res_busy,
  output reg         res_valid,       // one 32-lane beat
  output reg  [8:0]  res_rdtok,       // buffer READ token (input domain)
  output reg  [8:0]  res_tok,         // tokens COMPLETED in the OUTPUT
                                      // domain (merged when merging) --
                                      // the LN overlap gate
  output reg  [5:0]  res_sub,         // channel group within the token
  output reg         res_which,

  // ---------------- GEL: GELU row streamer ----------------
  input  wire        gel_go,
  output reg         gel_busy,
  output reg         gel_valid,
  output reg  [19:0] gel_idx,         // row index into the FC1 output stream
  input  wire        gel_out_valid,   // returning rows from wl_gelu

  // ---------------- CAP: K/V plane capture ----------------
  input  wire        cap_go,
  input  wire        cap_sel_v,
  input  wire        cap_stall,      // kvo FIFO almost-full
  output reg         cap_busy,
  output reg         cap_valid,
  output reg         cap_is_v,
  output reg  [8:0]  cap_tok,
  output reg  [4:0]  cap_chgrp
  //  SMX: the softmax unit (wl_softmax) sequences itself
);
  // ---- derived beat counts (live, from m_cur) ----------------------------
  //  RES beats are LANES(32)-wide: the residual bus (x port, addend read,
  //  adder) is one 32-lane word per beat, D / LANES beats per token.
  wire [5:0]  RES_PT = D / LANES;                  // 24 beats per token
  wire [19:0] RES_B  = m_cur * RES_PT;             // 197*24 = 4728
  wire [19:0] GELU_B = (m_cur * DFF) / LANES;      // 197*3072/32 = 18912
  wire [4:0]  CAP_CG = D_ATTN / LANES;             // 24 chgroups per token

  // ======================= RES ===========================================
  //  Internal counters hold the beat being issued; the output indices are
  //  registered copies set on the same edge as res_valid.
  //
  //  MERGE MODE (res_merge at go): the stream is reordered so the merge
  //  unit's G=2 grouping sees the right pairs CONSECUTIVELY:
  //    out_tok 0 (CLS): read token 0 TWICE per sub (avg(x,x) = x, exact);
  //    out_tok p >= 1 : read tokens 2p-1, 2p back-to-back per sub.
  //  res_rdtok carries the INPUT-domain read token; res_tok publishes the
  //  OUTPUT-domain (merged) progress for the next layer's LN gate.
  reg [19:0] res_cnt;
  reg [19:0] res_lim;                            // beat budget, latched at go:
                                                 // it does not follow m_cur,
                                                 // which the merge layer drops
                                                 // 197->99 at S_NEXT
  reg         res_drain;
  reg  [4:0]  res_tail;                            // write-tail drain counter
  //  RES16/RES8: the residual unit is RES_DIV-way time-multiplexed
  //  (wl_residual), so a beat is issued every RES_DIV cycles. Index copies
  //  and alpha reads keep their per-beat relation to res_valid.
  localparam integer RES_DIV = `RES_LANE_DIV;
  reg [1:0]  res_ph;
  reg [8:0]  tok_i;                              // output-domain token
  reg [5:0]  sub_i;
  reg        ph_i;                               // pair phase (merge mode)
  reg        mrg_q;
  wire [8:0] mtoks = (m_cur + 1) >> 1;           // 197 -> 99
  wire [8:0] in_tok = (tok_i == 0) ? 9'd0
                    : (tok_i*2 - 9'd1 + {8'd0, ph_i});         // 2t-1+ph
  wire [19:0] RES_BM = mtoks * RES_PT * 2;       // merge-mode beat count
  always @(posedge clk) begin
    if (!rst_n) begin
      res_busy <= 0; res_valid <= 0; res_cnt <= 0; res_tok <= 0;
      res_sub <= 0; res_which <= 0; tok_i <= 0; sub_i <= 0;
      ph_i <= 0; mrg_q <= 0; res_rdtok <= 0; res_lim <= 0;
      res_drain <= 0; res_tail <= 0; res_ph <= 0;
    end else begin
      res_valid <= 0;
      res_tok   <= tok_i;
      res_sub   <= sub_i;
      res_rdtok <= mrg_q ? in_tok : tok_i;
      if (res_go && !res_busy) begin
        res_busy <= 1; res_cnt <= 0; res_tok <= 0; res_sub <= 0;
        tok_i <= 0; sub_i <= 0; ph_i <= 0; res_rdtok <= 0; res_ph <= 0;
        res_which <= res_sel; mrg_q <= res_merge;
        res_lim <= res_merge ? RES_BM : RES_B;   // m_cur still 197 here
      end else if (res_busy) begin
        if (res_drain) begin
          //  WRITE-TAIL DRAIN. After the last input beat ~8 beats are
          //  still in flight (buf read, capture, 4-stage unit, merge,
          //  write). busy stays high until they are written, so that
          //  S_RSW/S_ENDW do not advance the layer under the tail:
          //  busy low means retired.
          res_tail <= res_tail + 1;
          //  the multiplexed unit adds RES_DIV-1 cycles of latency
          if (res_tail == 5'd15 + RES_DIV - 1) begin res_busy <= 0; res_drain <= 0; end
        end else if (RES_DIV > 1 && res_ph != 0) begin
          res_ph <= (res_ph == RES_DIV - 1) ? 2'd0 : res_ph + 2'd1;   // idle slot
        end else begin
          if (RES_DIV > 1) res_ph <= 2'd1;
          res_valid <= 1;
          res_cnt   <= res_cnt + 1;
          if (mrg_q && !ph_i)
            ph_i <= 1;                           // second of the pair next
          else begin
            ph_i <= 0;
            if (sub_i + 1 == RES_PT) begin
              sub_i <= 0;
              tok_i <= tok_i + 1;
            end else
              sub_i <= sub_i + 1;
          end
          if (res_cnt + 1 == res_lim) begin res_drain <= 1; res_tail <= 0; end
        end
      end
    end
  end

  // ======================= GEL ===========================================
  //  Started by gel_go; stays busy until every streamed row has come back
  //  from wl_gelu (a data dependency, not a fixed delay).
  reg [19:0] gel_cnt, gel_ret;
  always @(posedge clk) begin
    if (!rst_n) begin
      gel_busy <= 0; gel_valid <= 0; gel_cnt <= 0; gel_ret <= 0; gel_idx <= 0;
    end else begin
      gel_valid <= 0;
      if (gel_go && !gel_busy) begin
        gel_busy <= 1; gel_cnt <= 0; gel_ret <= 0; gel_idx <= 0;
      end else if (gel_busy) begin
        if (gel_cnt < GELU_B) begin
          gel_valid <= 1;
          gel_idx   <= gel_cnt;
          gel_cnt   <= gel_cnt + 1;
        end
        if (gel_out_valid) gel_ret <= gel_ret + 1;
        if (gel_cnt >= GELU_B && gel_ret + (gel_out_valid ? 1 : 0) >= GELU_B)
          gel_busy <= 0;
      end
    end
  end

  // ======================= CAP ===========================================
  reg [8:0] cap_t;
  reg [4:0] cap_c;
  always @(posedge clk) begin
    if (!rst_n) begin
      cap_busy <= 0; cap_valid <= 0; cap_t <= 0; cap_c <= 0;
      cap_is_v <= 0; cap_tok <= 0; cap_chgrp <= 0;
    end else begin
      cap_valid <= 0;
      if (cap_go && !cap_busy) begin
        cap_busy <= 1; cap_t <= 0; cap_c <= 0; cap_is_v <= cap_sel_v;
      end else if (cap_busy && !cap_stall) begin
        //  Chgrp-major iteration: tok inner, chgrp outer. The DDR tee then
        //  lays K/V out [plane][cg][tok], so each (head, plane) is one
        //  contiguous range (cgs 2h,2h+1 = 2*ntok consecutive beats).
        //  Consumers address by (tok, cg) carried on the beat, so the
        //  iteration order does not change their behavior. cap_stall
        //  throttles against the kvo FIFO (a 128b DMA cannot absorb
        //  256b/cyc bursts, and a deep FIFO would cost block RAM).
        cap_valid <= 1; cap_tok <= cap_t; cap_chgrp <= cap_c;
        if (cap_t + 1 == m_cur) begin
          cap_t <= 0;
          if (cap_c + 1 == CAP_CG)
            cap_busy <= 0;                         // plane done; keep this beat
          else
            cap_c <= cap_c + 1;
        end else
          cap_t <= cap_t + 1;
      end
    end
  end

endmodule
