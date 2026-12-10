// ============================================================================
//  wl_requant.v -- requantizer of the GEMM engine (one instance per WLCU
//  column in wl_proj_engine). 5-stage latency: the engine aligns its index
//  outputs to it. Arithmetic of the integer golden model (IntLinear in
//  golden/int_model.py):
//
//    code = clamp( ((acc + bias)*m0 + (1<<(14+sh))) >>> (15+sh) + zp , 0,255 )
//
//  bias is the ACCUMULATOR-DOMAIN bias_acc (the host loads the prm bias with
//  bias_acc; B_W=32 required). Rounding is half-up. The output is UINT8 with
//  the per-tensor zero-point zp_out (one value per GEMM pass).
//  Stages: s1 operand regs + acc+bias | s2 product | s3 product reg |
//  s4 +rnd, shift | s5 +zp, saturate.  Latency 5.
// ============================================================================
`include "vit_wl_params.vh"

module wl_requant #(
  parameter BP      = 16,
  parameter PMACV_W = 24,
  parameter M0_W    = 16,
  parameter SH_W    = 6,
  parameter B_W     = 32                 // bias_acc needs 32 (acc-domain)
)(
  input  wire                       clk,
  input  wire                       rst_n,
  input  wire                       in_valid,
  input  wire [BP*PMACV_W-1:0]      in1_flat,     // even channels 2j
  input  wire [BP*PMACV_W-1:0]      in2_flat,     // odd  channels 2j+1
  input  wire [2*BP*M0_W-1:0]       m0_flat,
  input  wire [2*BP*SH_W-1:0]       sh_flat,
  input  wire [2*BP*B_W-1:0]        bias_flat,    // ACC-DOMAIN bias_acc
  input  wire                       wrap_md,      // 1: ab := acc+bias wrapped to PMACV_W bits
  input  wire signed [15:0]         zp_out,       // per-tensor output zp
  output reg                        out_valid,
  output reg  [2*BP*8-1:0]          out_row       // channel-major UINT8 codes
);
  localparam N = 2*BP;
  integer j;
  reg               v1, v2, v3, v4;
  reg signed [29:0] ab1 [0:N-1];         // acc+bias: FC1 folds reach 2^28!
  reg signed [M0_W-1:0] m1 [0:N-1];
  //  AREA SWITCH RQ_NO_DSP (off by default). The requant multiply takes 32
  //  DSP per instance. The multiply feeds p2 DIRECTLY, so the use_dsp
  //  attribute binds and moves the 32 lanes of 30x16 into fabric.
  //  Implementation-only: the arithmetic is untouched, so bit-exactness
  //  holds by construction. p2 is REGISTERED, so the fabric multiplier gets
  //  a full cycle, and s3 is a pure pipe stage behind it.
  //  Enable with: +define+RQ_NO_DSP
`ifdef RQ_NO_DSP
  (* use_dsp = "no" *)
`endif
  reg signed [44:0] p2  [0:N-1];         // (acc+bias)*m0 <= 2^29*2^15
  reg signed [44:0] p3  [0:N-1];
  //  SHIFT = NARROW-RANGE MUX (no barrel shifter, no DSP). The SH range
  //  across ALL GEMMs and layers is [6..22], and ctx_sh = 5 occurs in
  //  L03..L06. So (p3 + 2^(14+sh)) >>> (15+sh) needs only a coarse >>4-step
  //  5:1 mux (s4) + a fine >>1-step 4:1 mux (s5) -- ~2 LUT levels/lane, ZERO
  //  DSPs. The mux base is 5: it covers sh in [5..24].
  //  CONSTRAINT: sh < 5 is outside the mux range ((sh-5) wraps and selects
  //  the default slice).
  reg        [1:0]  shf1 [0:N-1];        // fine  (sh-5) & 3
  reg        [2:0]  shc1 [0:N-1];        // coarse (sh-5) >> 2  (0..4)
  reg        [1:0]  shf2 [0:N-1], shf3 [0:N-1], shf4 [0:N-1];
  reg        [2:0]  shc2 [0:N-1], shc3 [0:N-1];
  reg signed [26:0] q4   [0:N-1];        // coarse-shifted value (>>19 min)
  reg signed [48:0] vo;
  reg signed [26:0] vq;                  // fine-shifted value temp
  reg signed [PMACV_W-1:0] a_l;
  reg signed [29:0] ab_w;                // acc+bias pre-wrap temp

  always @(posedge clk) begin
    if (!rst_n) begin
      v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; out_valid <= 0;
    end else begin
      // s1: operands + accumulator-domain bias add + shift decode
      v1 <= in_valid;
      for (j = 0; j < N; j = j + 1) begin
        if (j[0] == 1'b0) a_l = $signed(in1_flat[(j/2)*PMACV_W +: PMACV_W]);
        else              a_l = $signed(in2_flat[(j/2)*PMACV_W +: PMACV_W]);
        //  wrap_md (FC2 only): the PMACV field is mod-2^PMACV_W and FC2's
        //  -128 recenter drifts the acc by -(128-zp_in)*colsum past 2^21;
        //  the host folds +(128-zp_in)*colsum into bias, so the SUM is the
        //  small true value -- one more mod-2^PMACV_W wrap recovers it
        //  EXACTLY (|acc_true+bias| <= 128k << 2^21 across all 12 layers).
        //  FC1 must stay WIDE: its bias folds legitimately reach 2^28.
        ab_w   = a_l + $signed(bias_flat[j*B_W +: B_W]);
        ab1[j] <= wrap_md ? {{(30-PMACV_W){ab_w[PMACV_W-1]}}, ab_w[PMACV_W-1:0]}
                          : ab_w;
        m1[j]  <= $signed(m0_flat[j*M0_W +: M0_W]);
        shc1[j] <= (sh_flat[j*SH_W +: SH_W] - 6'd5) >> 2;
        shf1[j] <= (sh_flat[j*SH_W +: SH_W] - 6'd5) & 2'd3;
      end
      // s2: the requant multiply
      v2 <= v1;
      for (j = 0; j < N; j = j + 1) begin
        p2[j]  <= ab1[j] * m1[j];
        shc2[j] <= shc1[j];  shf2[j] <= shf1[j];
      end
      // s3: product register (DSP cascade pipe)
      v3 <= v2;
      for (j = 0; j < N; j = j + 1) begin
        p3[j]  <= p2[j];
        shc3[j] <= shc2[j];  shf3[j] <= shf2[j];
      end
      // s4: coarse shift (5:1 mux of constant >>19/23/27/31/35 slices).
      //     Round-half-up folds into s5 via the exact identity
      //     (p + 2^(s-1)) >>> s  ==  ((p >>> (s-1)) + 1) >>> 1.
      v4 <= v3;
      for (j = 0; j < N; j = j + 1) begin
        case (shc3[j])
          3'd0:    q4[j] <= p3[j] >>> 19;
          3'd1:    q4[j] <= p3[j] >>> 23;
          3'd2:    q4[j] <= p3[j] >>> 27;
          3'd3:    q4[j] <= p3[j] >>> 31;
          default: q4[j] <= p3[j] >>> 35;
        endcase
        shf4[j] <= shf3[j];
      end
      // s5: fine shift (4:1 mux), +1 >>1 round, +zp, saturate to uint8
      out_valid <= v4;
      for (j = 0; j < N; j = j + 1) begin
        vq = q4[j] >>> shf4[j];
        vo = ((vq + 27'sd1) >>> 1) + zp_out;
        out_row[j*8 +: 8] <= (vo > 255) ? 8'd255 : (vo < 0) ? 8'd0 : vo[7:0];
      end
    end
  end
endmodule
