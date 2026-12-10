// ============================================================================
//  wl_residual.v -- residual adder with PTF requantization (one beat).
//  Combines the previous activation codes with a GEMM-output row into the
//  next PTF uint8 codes, fully integer (golden model: int_model.py
//  ptf_residual_codes):
//
//    old9 = old_u8 - zp_old                  (9-bit recenter)
//    y9   = y_u8  - zp_y
//    A    = old9 << alpha_old[c]             (PTF weight, |A| <= 2040)
//    acc  = A*M0a + y9*M0b                   (host-aligned to ONE shift TS)
//    code = clamp(((acc + 1<<(TS+an[c]-1)) >>> (TS+an[c])) + zp_new, 0, 255)
//
//  M0a = round((base_old/base_new)*2^TS), M0b = round((s_y/base_new)*2^TS),
//  both < 2^17 (host picks TS; DSP 18-bit port). Per-channel alpha_old/
//  alpha_new come from the PTF-alpha stores (same ones the LN feeds use).
//  4-stage pipeline (recenter+PTF | 2 mults | add | shift+zp+sat), <=1
//  multiply per lane per stage.
// ============================================================================
`include "vit_wl_params.vh"

module wl_residual #(
  parameter LANES   = 32,
  parameter ALPHA_W = 2
)(
  input  wire                     clk,
  input  wire                     rst_n,
  // per-layer-pair constants (host)
  input  wire signed [17:0]       m0a,
  input  wire signed [17:0]       m0b,
  input  wire        [5:0]        ts,
  input  wire signed [15:0]       zp_old,
  input  wire signed [15:0]       zp_y,
  input  wire signed [15:0]       zp_new,
  // streams (one 32-lane beat per cycle)
  input  wire                     in_valid,
  input  wire [LANES*8-1:0]       old_row,      // previous activation u8 codes
  input  wire [LANES*8-1:0]       y_row,        // GEMM-output u8 codes
  input  wire [LANES*ALPHA_W-1:0] ao_flat,      // alpha_old per lane
  input  wire [LANES*ALPHA_W-1:0] an_flat,      // alpha_new per lane
  output reg                      out_valid,
  output reg  [LANES*8-1:0]       out_row       // next PTF u8 codes
);
`ifdef RES_TM
  // ---- RES16/RES8: RD-way time-multiplexed lanes --------------------------
  //  The sequencer issues a beat every RD cycles (wl_seq_coproc). Slice 0
  //  (lanes 0..SL-1) enters s1 on the in_valid cycle straight from the ports;
  //  the beat is held and slices 1..RD-1 follow on the next RD-1 cycles. Each
  //  slice runs the 4-stage arithmetic of the full-width path on SL lanes
  //  (2*SL DSPs), s4 writes its lanes of out_row, and out_valid rises with the
  //  last slice: latency 4 + RD-1. Lane-for-lane the same integer expressions
  //  -> bit-exact.
  localparam integer RD = `RES_LANE_DIV;
  localparam integer SL = LANES / RD;
  reg [LANES*8-1:0]       old_h, y_h;
  reg [LANES*ALPHA_W-1:0] ao_h, an_h;
  reg [1:0]               sc;                   // next held slice
  reg                     hbusy;
  wire [1:0]              sidx  = in_valid ? 2'd0 : sc;
  wire                    act   = in_valid | hbusy;
  wire [LANES*8-1:0]       old_s = in_valid ? old_row : old_h;
  wire [LANES*8-1:0]       y_s   = in_valid ? y_row   : y_h;
  wire [LANES*ALPHA_W-1:0] ao_s  = in_valid ? ao_flat : ao_h;
  wire [LANES*ALPHA_W-1:0] an_s  = in_valid ? an_flat : an_h;
  reg               v1, v2, v3;
  reg [1:0]         si1, si2, si3;
  reg signed [12:0] A1  [0:SL-1];
  reg signed [9:0]  y1  [0:SL-1];
  reg [ALPHA_W-1:0] an1 [0:SL-1], an2 [0:SL-1];
  reg [5:0]         shm1 [0:SL-1];
  reg signed [30:0] p1  [0:SL-1];
  reg signed [28:0] p2  [0:SL-1];
  reg signed [30:0] acc3 [0:SL-1];
  reg signed [31:0] vsh;
  reg signed [31:0] vq;
  reg signed [9:0]  o9;
  integer j;

  always @(posedge clk) begin
    if (!rst_n) begin
      v1 <= 0; v2 <= 0; v3 <= 0; out_valid <= 0; hbusy <= 0; sc <= 0;
    end else begin
      // slice sequencer
      if (in_valid) begin
        old_h <= old_row; y_h <= y_row; ao_h <= ao_flat; an_h <= an_flat;
        hbusy <= 1'b1; sc <= 2'd1;
      end else if (hbusy) begin
        if (sc == RD - 1) begin hbusy <= 1'b0; sc <= 2'd0; end
        else sc <= sc + 2'd1;
      end
      // s1: recenter + PTF shift (slice sidx)
      v1 <= act;  si1 <= sidx;
      for (j = 0; j < SL; j = j + 1) begin
        o9     = $signed({1'b0, old_s[(sidx*SL + j)*8 +: 8]}) - zp_old;
        A1[j] <= $signed(o9) <<< ao_s[(sidx*SL + j)*ALPHA_W +: ALPHA_W];
        y1[j] <= $signed({1'b0, y_s[(sidx*SL + j)*8 +: 8]}) - zp_y;
        an1[j] <= an_s[(sidx*SL + j)*ALPHA_W +: ALPHA_W];
      end
      // s2: the two aligned multiplies
      v2 <= v1;  si2 <= si1;
      for (j = 0; j < SL; j = j + 1) begin
        p1[j]  <= A1[j] * m0a;
        p2[j]  <= y1[j] * m0b;
        an2[j] <= an1[j];
      end
      // s3: add + hoisted shift amount
      v3 <= v2;  si3 <= si2;
      for (j = 0; j < SL; j = j + 1) begin
        acc3[j] <= p1[j] + p2[j];
        shm1[j] <= ts + an2[j] - 6'd1;
      end
      // s4: round, per-channel shift, +zp, saturate -> this slice's lanes
      out_valid <= v3 && (si3 == RD - 1);
      if (v3)
        for (j = 0; j < SL; j = j + 1) begin
          vq  = acc3[j] >>> shm1[j];
          vsh = ((vq + 32'sd1) >>> 1) + zp_new;
          out_row[(si3*SL + j)*8 +: 8] <= (vsh > 255) ? 8'd255 :
                                          (vsh < 0)   ? 8'd0   : vsh[7:0];
        end
    end
  end
`ifndef SYNTHESIS
  always @(posedge clk) if (rst_n && in_valid && hbusy)
    $display("ERROR wl_residual: beat arrived while slices %0d..%0d of the previous one are pending (t=%0t)", sc, RD-1, $time);
`endif
`else
  reg               v1, v2, v3;
  reg signed [12:0] A1  [0:LANES-1];            // old9<<ao, |.| <= 2040
  reg signed [9:0]  y1  [0:LANES-1];
  reg [ALPHA_W-1:0] an1 [0:LANES-1], an2 [0:LANES-1], an3 [0:LANES-1];
  reg [5:0]         shm1 [0:LANES-1];   // ts+an-1, precomputed at s3
  //  The two products are 13x18 and 10x18. By default they map to DSPs
  //  (64 DSPs at 32 lanes). RES_NO_DSP moves them to fabric (use_dsp="no");
  //  this changes the IMPLEMENTATION only, the arithmetic is untouched.
  //  Both products are REGISTERED, so a LUT multiplier gets a full cycle.
  //  RES_NO_DSP is off by default: the fabric multipliers take a large
  //  number of LUTs.
`ifdef RES_NO_DSP
  (* use_dsp = "no" *)
`endif
  reg signed [30:0] p1  [0:LANES-1];     // A(13b)*m0a(18b) <= 2^29
`ifdef RES_NO_DSP
  (* use_dsp = "no" *)
`endif
  reg signed [28:0] p2  [0:LANES-1];     // y9(10b)*m0b <= 2^27
  reg signed [30:0] acc3 [0:LANES-1];    // p1+p2 <= 2^29+2^27
  reg signed [31:0] vsh;
  reg signed [31:0] vq;
  reg signed [9:0]  o9;
  reg [5:0] sh;
  integer j;

  always @(posedge clk) begin
    if (!rst_n) begin
      v1 <= 0; v2 <= 0; v3 <= 0; out_valid <= 0;
    end else begin
      // s1: recenter + PTF shift
      v1 <= in_valid;
      for (j = 0; j < LANES; j = j + 1) begin
        o9     = $signed({1'b0, old_row[j*8 +: 8]}) - zp_old;
        A1[j] <= $signed(o9) <<< ao_flat[j*ALPHA_W +: ALPHA_W];
        y1[j] <= $signed({1'b0, y_row[j*8 +: 8]}) - zp_y;
        an1[j] <= an_flat[j*ALPHA_W +: ALPHA_W];
      end
      // s2: the two aligned multiplies
      v2 <= v1;
      for (j = 0; j < LANES; j = j + 1) begin
        p1[j]  <= A1[j] * m0a;
        p2[j]  <= y1[j] * m0b;
        an2[j] <= an1[j];
      end
      // s3: add, and PRECOMPUTE the shift amount. A `ts + an - 1` add
      //  inside s4 puts a 6-bit add in front of the barrel shifter and
      //  makes that stage 13 logic levels. ts is a per-layer constant
      //  and is stable across a pass, so hoisting is exact.
      v3 <= v2;
      for (j = 0; j < LANES; j = j + 1) begin
        acc3[j] <= p1[j] + p2[j];
        an3[j]  <= an2[j];
        shm1[j] <= ts + an2[j] - 6'd1;
      end
      // s4: round, per-channel shift, +zp, saturate.
      //  NO 32-bit rounding-constant add (a variable 1<<<(sh-1) built into
      //  a 31-bit add, then a barrel, then the saturate compare is 15 logic
      //  levels / 7 CARRY8). The stage uses the EXACT identity that
      //  wl_requant also uses:
      //        (p + 2^(s-1)) >>> s  ==  ((p >>> (s-1)) + 1) >>> 1
      //  so the wide add becomes a +1 on an already-shifted narrow value.
      //  Exact for every sign (floor semantics on both sides); sh = ts +
      //  an >= 13 here, so sh-1 never underflows.
      out_valid <= v3;
      for (j = 0; j < LANES; j = j + 1) begin
        vq  = acc3[j] >>> shm1[j];
        vsh = ((vq + 32'sd1) >>> 1) + zp_new;
        out_row[j*8 +: 8] <= (vsh > 255) ? 8'd255 :
                             (vsh < 0)   ? 8'd0   : vsh[7:0];
      end
    end
  end
`endif
endmodule
