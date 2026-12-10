// ============================================================================
//  wl_merge_write.v -- token-row merge (average pooling) on the write path.
//
//  Sits between the engine's INT8 output-row stream and the FM buffer.
//  In merge mode (G = 2 or 3), it average-pools every G consecutive TOKEN
//  rows on the fly: rows of a group are summed lane-wise as they arrive and
//  the rounded mean is emitted as ONE merged row after the group's last
//  input beat. Downstream layers then stream M/G rows. The merge schedule is
//  static (cfg_g): the unit has no gather, no similarity compute, no sorter
//  and no merge map. G=1 is a registered bypass through the same stages.
//
//  Stages: s1 latches the group sum; s2a takes the magnitude and the
//  constant product for /3; s2b computes the rounded mean (magnitude divide,
//  round-half-away-from-zero, +128 saturated to +127) and restores the sign.
//  All arithmetic in LUTs (use_dsp off).
// ============================================================================
`include "vit_wl_params.vh"

(* use_dsp = "no" *)
module wl_merge_write #(
  parameter LANES = 32                    // int8 lanes per beat (2*BP)
)(
  input  wire                    clk,
  input  wire                    rst_n,
  // config: 1, 2 or 3 (static per layer-transition; changed only when idle)
  input  wire [1:0]              cfg_g,
  // input row stream (one TOKEN row per beat, LANES int8)
  input  wire                    in_valid,
  input  wire                    in_last,       // last token row of the tile
  input  wire [LANES*8-1:0]      in_row,
  // merged output row stream (three register stages after the group-final beat)
  output reg                     out_valid,
  output reg  [LANES*8-1:0]      out_row
);
  reg signed [9:0] acc  [0:LANES-1];      // group accumulators (3 * int8)
  reg signed [9:0] gsum [0:LANES-1];      // s1: latched group sums
  reg        [9:0] amag [0:LANES-1];      // s2a: |sum|
  reg        [20:0] prd [0:LANES-1];      // s2a: |sum| * 683 (for /3)
  reg [LANES-1:0]  sgn;                   // s2a: sign of each sum
  reg [1:0] gcnt;
  reg       emit_p, emit_q;               // s1->s2a, s2a->s2b valids
  reg [1:0] gdiv_p, gdiv_q;               // divisor riding the pipe

  wire [1:0] G = (cfg_g == 2'd0) ? 2'd1 : cfg_g;

  integer i;
  reg signed [9:0]  s;
  reg        [9:0]  a;
  reg        [8:0]  q;
  reg signed [7:0]  mean;

  always @(posedge clk) begin
    if (!rst_n) begin
      out_valid <= 1'b0; emit_p <= 1'b0; emit_q <= 1'b0;
      gcnt <= 2'd0; gdiv_p <= 2'd1; gdiv_q <= 2'd1;
      for (i = 0; i < LANES; i = i + 1) acc[i] <= 10'sd0;
    end else begin
      out_valid <= 1'b0;

      // ---- stage 2b: round, saturate, negate ----
      if (emit_q) begin
        for (i = 0; i < LANES; i = i + 1) begin
          case (gdiv_q)
            2'd1:    q = amag[i][8:0];                      // /1
            2'd2:    q = (amag[i] + 10'd1) >> 1;            // /2, half away
            default: q = (prd[i] + 21'd1024) >> 11;         // /3 exact, 0..384
          endcase
          if (!sgn[i] && q > 9'd127) q = 9'd127;            // sat +128 -> 127
          mean = sgn[i] ? -$signed({1'b0, q[7:0]})
                        :  $signed({1'b0, q[7:0]});
          out_row[i*8 +: 8] <= mean;
        end
        out_valid <= 1'b1;
      end
      emit_q <= emit_p;
      gdiv_q <= gdiv_p;

      // ---- stage 2a: magnitude + constant product ----
      if (emit_p) begin
        for (i = 0; i < LANES; i = i + 1) begin
          a = gsum[i][9] ? (~gsum[i] + 10'sd1) : gsum[i];
          amag[i] <= a;
          prd[i]  <= a * 21'd683;                           // 683/2048 ~ 1/3
          sgn[i]  <= gsum[i][9];
        end
      end
      emit_p <= 1'b0;

      // ---- stage 1: accumulate rows; latch the sum on the group end ----
      if (in_valid) begin
        if (G == 2'd1) begin
          for (i = 0; i < LANES; i = i + 1)
            gsum[i] <= $signed(in_row[i*8 +: 8]);
          gdiv_p <= 2'd1; emit_p <= 1'b1;                   // registered bypass
        end else begin
          for (i = 0; i < LANES; i = i + 1) begin
            s = acc[i] + $signed(in_row[i*8 +: 8]);
            if (gcnt == G-1 || in_last) begin
              gsum[i] <= s;  acc[i] <= 10'sd0;
            end else acc[i] <= s;
          end
          if (gcnt == G-1 || in_last) begin
            gdiv_p <= in_last ? (gcnt + 2'd1) : G;
            emit_p <= 1'b1;
            gcnt   <= 2'd0;
          end else gcnt <= gcnt + 2'd1;
        end
      end
    end
  end
endmodule
