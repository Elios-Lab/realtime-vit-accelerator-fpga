// ============================================================================
//  wl_ln_apply.v -- LayerNorm APPLY pipeline (stream-fed LayerNorm), stages
//  s1-s10. The per-token statistics are INPUTS: ap_mean is read in s1, the
//  inv_std mantissa ap_inv_m in s2 and the exponent ap_inv_e in s3. They are
//  not sampled into pipeline registers. The caller presents ap_mean with the
//  beats of a token, ap_inv_m one cycle later and ap_inv_e two cycles later,
//  and holds each one stable until the last beat of the token has passed the
//  stage that reads it.
// ============================================================================
`include "vit_wl_params.vh"

module wl_ln_apply #(
  parameter LANES   = 32,
  parameter ALPHA_W = 2,
  parameter CW      = 9,                  // LN input code width (9-bit signed)
  parameter M0_W    = 16,
  parameter SH_W    = 6
)(
  input  wire                     clk,
  input  wire                     rst_n,
  // scalar requant of the LN output (per tensor)
  input  wire signed [M0_W-1:0]   ln_m0,
  input  wire        [SH_W-1:0]   ln_sh,          // ts = 15 + ln_sh
  input  wire signed [15:0]       ln_zp,          // output zero-point (uint8)
  // per-channel gamma (Q12 int16) / beta (Q12 int32) for the LANES of this beat
  input  wire [LANES*18-1:0]      gamma_flat,   // Q12 int18 (gamma to 77k)
  input  wire [LANES*32-1:0]      beta_flat,
  // per-token statistics (from wl_ln_tail, through the statistics RAM of wl_layernorm)
  input  wire signed [17:0]       ap_mean,
  input  wire        [9:0]        ap_inv_m,       // inv_std = ap_inv_m << ap_inv_e (10 significant bits)
  input  wire        [4:0]        ap_inv_e,       //      m sampled at s2, e at s3 (caller delays e one more cycle)
  // apply stream (same order + alpha as the stats stream)
  input  wire                     ap_valid,
  input  wire [LANES*CW-1:0]      ap_row,
  input  wire [LANES*ALPHA_W-1:0] ap_alpha,
  output reg                      out_valid,
  output reg  [LANES*8-1:0]       out_row          // UINT8 output
);
  //  Output ROUNDING: round-to-nearest at the final shift.
  //  +2^(14+sh) before >>>(15+sh), added into the s8 product register (no
  //  extra adder in s9). Golden model: int_model.py, LNRND (default on).
  //  -d LN_TRUNC selects the truncating LN. Real sh = 8..12, so the constant
  //  is at most 2^26 and fits r8_lo.
`ifdef LN_TRUNC
  localparam integer LN_RND = 0;
`else
  localparam integer LN_RND = 1;
`endif
  wire signed [38:0] ln_rnd = (LN_RND != 0 && ln_sh <= 6'd23) ? (39'sd1 <<< (14 + ln_sh)) : 39'sd0;

  // ---------- apply pipeline ----------------------------------------------
  //  s1  dd = xq - mean                          (+ gamma/beta latch)
  //  s2  q2 = dd * inv_m                         DSP, 19x11
  //  s3  q3 = q2 << inv_e                        == dd * inv_std
  //  s4  xn  = q3 >>> 12
  //  s5  m   = xn * gamma                        DSP
  //  s6  pxg = m >>> 16
  //  s7  wb  = pxg + beta
  //  s8  r_lo = wb[14:0]*m0 + rnd, r_hi = wb[29:15]*m0     2 DSP
  //  s9  pm  = (r_lo + r_hi<<15) >>> 15          registered
  //  s10 out = sat8((pm >>> sh) + zp)
  //  With LN_GFOLD: s5 is f = xn*m0 + rnd (one DSP), s6..s8 are pipe stages
  //  and s9 is pm = f >>> 15.
  reg               v1, v2, v3, v4, v5, v6, v7, v8;
  reg signed [18:0] dd1  [0:LANES-1];
  reg signed [17:0] g1 [0:LANES-1], g2 [0:LANES-1], g3 [0:LANES-1], g4 [0:LANES-1];
  reg signed [17:0] b1 [0:LANES-1], b2 [0:LANES-1], b3 [0:LANES-1], b4 [0:LANES-1],
                    b5 [0:LANES-1], b6 [0:LANES-1];
  //  inv_std has only 10 significant bits (sigt in the tail), so it is carried as m << e
  //  and dd x inv = (dd x m) << e: ONE 19x11 DSP product (s2) and a barrel shift (s3).
  //  The wb x m0 product is split for the DSP48E2 (27x18 signed), same integer value:
  //    wb(30) x m0(16)   = {0,wb[14:0]} x m0 + (wb[29:15] x m0) << 15         (2 DSP)
  //  With m5 (xn x gamma, 1 DSP) the apply takes 128 DSP for 32 lanes.
  (* use_dsp = "yes" *) reg signed [29:0] q2 [0:LANES-1];      // dd x m
  reg signed [48:0] q3 [0:LANES-1];                            // (dd x m) << e == dd x inv
  reg signed [26:0] xn4  [0:LANES-1];       // A port
  (* use_dsp = "yes" *) reg signed [44:0] m5 [0:LANES-1];   // xn * gamma
  reg signed [28:0] pxg6 [0:LANES-1];
  reg signed [29:0] wb7  [0:LANES-1];
  (* use_dsp = "yes" *) reg signed [38:0] r8_lo [0:LANES-1];  // wb[14:0] x m0 + rnd
  (* use_dsp = "yes" *) reg signed [32:0] r8_hi [0:LANES-1];  // wb[29:15] x m0
  reg signed [37:0] pm9_r [0:LANES-1];       // registered (wb*m0)>>>15
`ifdef LN_GFOLD
  //  xn (27 b) x m0 (16 b) + rnd (<= 2^37) < 2^44 -> 45 b signed
  (* use_dsp = "yes" *) reg signed [44:0] f5 [0:LANES-1];
  reg signed [44:0] f6 [0:LANES-1], f7 [0:LANES-1], f8 [0:LANES-1];
`endif
  reg v9;                                     // s9 valid
  reg signed [48:0] full_s4, full_s9;
  reg signed [48:0] vout;
  reg signed [CW-1:0] ap_code;
  reg [ALPHA_W-1:0] ap_a;
  integer j;
  always @(posedge clk) begin
    if (!rst_n) begin
      v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; v5 <= 0; v6 <= 0; v7 <= 0; v8 <= 0; v9 <= 0;
      out_valid <= 0; out_row <= 0;
    end else begin
      // s1: ap_mean is read HERE
      v1 <= ap_valid;
      for (j = 0; j < LANES; j = j + 1) begin
        ap_code = $signed(ap_row[j*CW +: CW]);
        ap_a    = ap_alpha[j*ALPHA_W +: ALPHA_W];
        dd1[j] <= (($signed(ap_code) <<< ap_a) <<< 5) - ap_mean;
        g1[j]  <= $signed(gamma_flat[j*18 +: 18]);
        b1[j]  <= $signed(beta_flat[j*32 +: 32]);
      end
      // s2: the inv_std mantissa ap_inv_m is read HERE
      v2 <= v1;
      for (j = 0; j < LANES; j = j + 1) begin
        q2[j] <= dd1[j] * $signed({1'b0, ap_inv_m});               // 19 x 11
        g2[j] <= g1[j];  b2[j] <= b1[j];
      end
      // s3: the inv_std exponent ap_inv_e is read HERE
      v3 <= v2;
      for (j = 0; j < LANES; j = j + 1) begin
        q3[j] <= $signed(q2[j]) <<< ap_inv_e;                       // == dd x inv (49-bit context)
        g3[j] <= g2[j];  b3[j] <= b2[j];
      end
      // s4
      v4 <= v3;
      for (j = 0; j < LANES; j = j + 1) begin
        full_s4 = q3[j];                                 // == dd * inv
        xn4[j] <= full_s4 >>> 12;
        g4[j] <= g3[j];  b4[j] <= b3[j];
`ifndef SYNTHESIS
        if (v3 && ((full_s4 >>> 12) > 49'sd67108863 || (full_s4 >>> 12) < -49'sd67108864))
          $display("ERROR wl_ln_apply: xn %0d exceeds 27 b (t=%0t)", full_s4 >>> 12, $time);
`endif
      end
`ifdef LN_GFOLD
      // LN_GFOLD (golden model: int_model.py _ln_fold_out): gamma/beta live in the NEXT
      //  GEMM's weights/bias; the LN emits z = xn / 2^16 on its own uint8 scale:
      //    v = ((xn*m0 + rnd) >> (15+sh)) + zp     (m0, sh, zp = the z quantizer's)
      //  ONE DSP (27x16 + C) replaces the gamma DSP and the two-DSP wb x m0 split.
      //  s6..s8 are pure pipe stages so the latency (and every timing contract
      //  behind out_valid) is the same with and without LN_GFOLD.
      //  (a >> 15) >> sh == a >> (15+sh) (floor).
      v5 <= v4;
      for (j = 0; j < LANES; j = j + 1)
        f5[j] <= xn4[j] * ln_m0 + ln_rnd;
      v6 <= v5;
      for (j = 0; j < LANES; j = j + 1) f6[j] <= f5[j];
      v7 <= v6;
      for (j = 0; j < LANES; j = j + 1) f7[j] <= f6[j];
      v8 <= v7;
      for (j = 0; j < LANES; j = j + 1) f8[j] <= f7[j];
`ifndef SYNTHESIS
      if (v8 && LN_RND != 0 && ln_sh > 6'd23)
        $display("ERROR wl_ln_apply: ln_sh=%0d > 23, rounding constant does not fit (t=%0t)", ln_sh, $time);
`endif
      v9 <= v8;
      for (j = 0; j < LANES; j = j + 1)
        pm9_r[j] <= f8[j] >>> 15;
`else
      // s5: DSP multiply
      v5 <= v4;
      for (j = 0; j < LANES; j = j + 1) begin
        m5[j] <= xn4[j] * g4[j];
        b5[j] <= b4[j];
      end
      // s6
      v6 <= v5;
      for (j = 0; j < LANES; j = j + 1) begin
        pxg6[j] <= m5[j] >>> 16;
        b6[j]   <= b5[j];
      end
      // s7
      v7 <= v6;
      for (j = 0; j < LANES; j = j + 1)
        wb7[j] <= pxg6[j] + b6[j];
      // s8: m0 sampled here (per tensor, stable across the pass)
      v8 <= v7;
      for (j = 0; j < LANES; j = j + 1) begin
        //  ln_m0 is SIGNED 16-bit
        r8_lo[j] <= $signed({1'b0, wb7[j][14:0]}) * ln_m0 + ln_rnd;   // 16 x 16 (+C), with the rounding constant
        r8_hi[j] <= $signed(wb7[j][29:15])        * ln_m0;            // 15 x 16
      end
`ifndef SYNTHESIS
      if (v8 && LN_RND != 0 && ln_sh > 6'd23)
        $display("ERROR wl_ln_apply: ln_sh=%0d > 23, rounding constant does not fit (t=%0t)", ln_sh, $time);
`endif
      // s9: the 49-bit product sum is REGISTERED here. Without the register this
      // stage (49-b add + barrel shift + add + saturate) is 17-19 logic levels.
      // full_s9 keeps the 49-bit context. The collector in wl_layernorm is
      // self-timed on out_valid.
      v9 <= v8;
      for (j = 0; j < LANES; j = j + 1) begin
        full_s9  = r8_lo[j] + (r8_hi[j] <<< 15);            // == wb * m0 + rnd (49 b)
        pm9_r[j] <= full_s9 >>> 15;
      end
`endif
      // s10: shift, zero-point, saturate
      out_valid <= v9;
      for (j = 0; j < LANES; j = j + 1) begin
        vout = (pm9_r[j] >>> ln_sh) + $signed(ln_zp);
        out_row[j*8 +: 8] <= (vout > 255) ? 8'd255 :
                             (vout < 0)   ? 8'd0   : vout[7:0];
      end
    end
  end
endmodule
