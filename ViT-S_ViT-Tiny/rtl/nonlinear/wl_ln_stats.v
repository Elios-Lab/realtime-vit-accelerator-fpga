// ============================================================================
//  wl_ln_stats.v -- LayerNorm statistics accumulator (stream-fed LayerNorm).
//  Stages s1-s4 accumulate sum(code<<alpha) and sum((code^2)<<(2*alpha))
//  over the D/LANES beats of a token. The mean / inv_std FSM is in
//  wl_ln_tail.v and the apply pipeline in wl_ln_apply.v.
//
//  Interface: on the edge that accumulates the BEATS-th beat, acc_valid is
//  registered high for ONE cycle and acc_sum_ca / acc_sum_x2 carry the
//  freshly accumulated sum_ca / sum_x2. The global scales (sum_ca<<5,
//  sum_x2<<10) are NOT applied here; the tail applies them.
// ============================================================================
`include "vit_wl_params.vh"

module wl_ln_stats #(
  parameter D       = `VIT_D,            // 768
  parameter LANES   = 32,
  parameter ALPHA_W = 2,
  parameter CW      = 9                   // LN input code width (9-bit signed)
)(
  input  wire                     clk,
  input  wire                     rst_n,
  // statistics stream (LANES CW-bit codes + LANES alpha/cycle, D/LANES beats)
  input  wire                     st_valid,
  input  wire                     st_first,
  input  wire [LANES*CW-1:0]      st_row,
  input  wire [LANES*ALPHA_W-1:0] st_alpha,
  // per-token result: 1-cycle pulse, sums un-shifted (as accumulated)
  output reg                      acc_valid,
  output wire signed [22:0]       acc_sum_ca,
  output wire signed [42:0]       acc_sum_x2
);
  localparam integer BEATS = D / LANES;

  // ---------- pass 1: accumulate sum(xq) and sum(xq*xq) ----------
  // widths narrowed to proven ranges (code int8, alpha<=3 => xq<=2^15; sum_x
  // <= 768*2^15 ~ 2^25; xq^2 <= 2^30, sum_x2 <= 768*2^30 ~ 2^40).
  integer i;
  reg signed [42:0] sum_x2;                // accum sum(sq); <<10 in the tail
  reg [$clog2(BEATS):0] st_cnt;
  //  STAGED stats pipe (a flat 32-input sum is a 31-adder ripple chain, too
  //  long for one cycle).
  //  s1: per-lane ca = code<<alpha (13b) and sq = (code*code)<<(2*alpha)
  //  s2: 4-lane partials; s3: totals; s4: accumulate. Global scales applied
  //  in the tail: sum_x<<5 (= sum xq), sum_x2<<10 (= sum xq^2) -- exact
  //  identities, keeps the squares small.
  localparam integer NP = LANES/4;
  reg               sv1, sf1, sv2, sf2, sv3, sf3;
  reg signed [12:0] ca_r  [0:LANES-1];     // code<<a, |.| <= 2040
  //  code_l is CW=9 bits, so this is a 9x9 multiply. Vivado maps it to a
  //  DSP48E2 by default (32 DSPs, one per lane); use_dsp="no" keeps the
  //  product in LUTs (~60 per lane). The attribute changes only the
  //  IMPLEMENTATION, never the arithmetic.
  (* use_dsp = "no" *)
  reg signed [24:0] sq_r  [0:LANES-1];     // (code^2)<<2a <= 2040*2040
  reg signed [14:0] px_r  [0:NP-1];        // 4-lane ca partials
  reg signed [26:0] pq_r  [0:NP-1];        // 4-lane sq partials
  reg signed [17:0] tx_r;                  // ca total
  reg signed [31:0] tx2_r;                 // sq total
  reg signed [22:0] sum_ca;                // sum(code<<a) <= 768*2040 ~ 2^21
  reg signed [CW-1:0] code_l;
  reg [ALPHA_W-1:0] a_l;

  assign acc_sum_ca = sum_ca;
  assign acc_sum_x2 = sum_x2;

  always @(posedge clk) begin
    if (!rst_n) begin
      sum_x2 <= 0; st_cnt <= 0; acc_valid <= 0;
      sv1 <= 0; sf1 <= 0; sv2 <= 0; sf2 <= 0; sv3 <= 0; sf3 <= 0; sum_ca <= 0;
    end else begin
      acc_valid <= 0;
      // ---- staged stats pipe (one short stage per cycle) ----
      sv1 <= st_valid; sf1 <= st_first;
      if (st_valid)
        for (i = 0; i < LANES; i = i + 1) begin
          code_l   = $signed(st_row[i*CW +: CW]);
          a_l      = st_alpha[i*ALPHA_W +: ALPHA_W];
          ca_r[i] <= $signed(code_l) <<< a_l;
          sq_r[i] <= ($signed(code_l) * $signed(code_l)) <<< {a_l, 1'b0};
        end
      sv2 <= sv1; sf2 <= sf1;
      if (sv1)
        for (i = 0; i < NP; i = i + 1) begin
          px_r[i] <= ca_r[4*i] + ca_r[4*i+1] + ca_r[4*i+2] + ca_r[4*i+3];
          pq_r[i] <= sq_r[4*i] + sq_r[4*i+1] + sq_r[4*i+2] + sq_r[4*i+3];
        end
      sv3 <= sv2; sf3 <= sf2;
      if (sv2) begin
        tx_r  <= ((px_r[0]+px_r[1]) + (px_r[2]+px_r[3]))
               + ((px_r[4]+px_r[5]) + (px_r[6]+px_r[7]));
        tx2_r <= ((pq_r[0]+pq_r[1]) + (pq_r[2]+pq_r[3]))
               + ((pq_r[4]+pq_r[5]) + (pq_r[6]+pq_r[7]));
      end
      if (sv3) begin
        if (sf3) begin
          sum_ca <= tx_r; sum_x2 <= tx2_r; st_cnt <= 1;
        end else begin
          sum_ca <= sum_ca + tx_r; sum_x2 <= sum_x2 + tx2_r;
          st_cnt <= st_cnt + 1;
        end
        if ((sf3 && BEATS==1) || (!sf3 && st_cnt==BEATS-1))
          acc_valid <= 1'b1;                 // token complete: sums go to the tail
      end
    end
  end
endmodule
