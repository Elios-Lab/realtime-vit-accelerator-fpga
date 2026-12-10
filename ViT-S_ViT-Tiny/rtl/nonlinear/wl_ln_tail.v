// ============================================================================
//  wl_ln_tail.v -- per-token LayerNorm statistics tail with tables.
//  (mean = sum/D, var, std truncated to 10 significant bits, inv_std = 2^28/std
//   truncated to 10 significant bits.)
//
//  The /D divisions are radix-4 restoring (21 cycles). Square root and
//  reciprocal come from tables:
//    * floor-sqrt: for var >= 2^18 (std >= 512), k = msb(var)/2 (= msb(std)),
//      var' = var >> 2(k-9) in [2^18, 2^20), M0 = T[var' >> 8] with
//      T[i] = floor(sqrt(i << 8)), M = M0 + ((M0+1)^2 <= var'); then
//      std_t = M << (k-9) == sigt(floor(sqrt(var))) EXACTLY.
//      For var < 2^18 a 32-iteration restoring sqrt is used (exact,
//      rare: an LN input token with std < 512 after the <<5 PTF scaling).
//    * 1/std: inv_std = sigt(floor(2^28 / std_t)) with std_t = M << sh is
//      sigt(floor(2^28 / M)) >> sh (nested-floor identity) = rc_tab[M] as
//      {e, m} (10-bit mantissa, 5-bit exponent), inv_std = m << (e - sh).
//      e >= 9 for every M, sh <= 6, so the mantissa is never clipped.
//    * outputs inv_m / inv_e (the mantissa form) for wl_ln_apply; inv_std
//      itself is also produced (m << e).
//  Fast-path latency ~29 cycles. The table path uses no DSP (the 11x11
//  correction product is forced to fabric) and two small ROMs (4096x10,
//  1024x15).
//  busy is high from go until the tail is back in idle; done is a 1-cycle
//  pulse with mean, inv_std, inv_m and inv_e valid.
// ============================================================================
`include "vit_wl_params.vh"

module wl_ln_tail #(
  parameter D = `VIT_D                    // 768
)(
  input  wire                  clk,
  input  wire                  rst_n,
  input  wire                  go,          // 1-cycle pulse with the sums
  input  wire signed [22:0]    in_sum_ca,   // sum(code<<a), un-shifted
  input  wire signed [42:0]    in_sum_x2,   // sum((code^2)<<2a), un-shifted
  output wire                  busy,
  output reg                   done,        // 1-cycle pulse
  output reg  signed [17:0]    mean,        // trunc(sum/D), |.| <= 32768
  output reg  signed [29:0]    inv_std,     // (1<<28)/std, 10 significant bits (= inv_m << inv_e)
  output reg         [9:0]     inv_m,       // mantissa of inv_std
  output reg         [4:0]     inv_e        // exponent of inv_std
);
  reg signed [27:0] sum_x;                 // sum_ca<<5 (set on go)
  reg signed [42:0] sum_x2;                // local copy, <<10 on go

`ifdef LN_WIDE
  initial begin $display("FATAL wl_ln_tail: LN_WIDE is not supported by the table tail"); $finish; end
`endif
  localparam integer LN_SIG = 10;
  function [29:0] sigt;                    // floor to LN_SIG significant bits (slow path only)
    input [29:0] v;
    integer b, msb;
    begin
      msb = 0;
      for (b = 0; b < 30; b = b + 1) if (v[b]) msb = b;
      if (msb > LN_SIG - 1)
        sigt = (v >> (msb - LN_SIG + 1)) << (msb - LN_SIG + 1);
      else
        sigt = v;
    end
  endfunction

  // ---------- ROMs ----------
  reg [9:0]  sq_tab [0:4095];              // floor(sqrt(i << 8))
  reg [14:0] rc_tab [0:1023];              // {e[4:0], m[9:0]} of sigt(floor(2^28 / M))
  initial begin
`include "ln_sqrt_tab.vh"
`include "ln_recip_tab.vh"
  end

  // ---------- mean / var FSM registers ----------
  reg signed [31:0] msq;                   // E(x^2) <= 2^30
  reg        [63:0] sq_v;
  reg        [63:0] sq_root;
  reg        [63:0] sq_msk;
  reg signed [34:0] sq_vtmp;
  reg [5:0] sq_idx;
  reg [10:0] dR1, dR2;                      // remainders (< D)
  reg [17:0] dQ1;                           // |sum_x|/D  <= 2^15
  reg [31:0] dQ2;                           // sum_x2/D   <= 2^30
  reg [27:0] dmag;                          // |sum_x|
  reg        msign;
  reg [5:0]  d_i;
  reg [11:0] t1, t2;
  reg [1:0]  qd1, qd2;
  localparam [11:0] D1 = D[11:0];
  localparam [11:0] D2 = D[11:0] << 1;
  localparam [11:0] D3 = (D[11:0] << 1) + D[11:0];
  reg signed [34:0] m2;                     // registered mean*mean (DSP)

  // ---------- table path registers ----------
  reg [4:0]  kv;                            // msb(var), 0..30
  reg [3:0]  kq;                            // k = msb(std) = kv >> 1
  reg [2:0]  sh;                            // k - 9 (fast path), 0 (slow path)
  reg [19:0] vp;                            // var' = var >> 2(k-9), in [2^18, 2^20)
  reg [9:0]  m0q;                           // table estimate
  reg [10:0] m1q;                           // M0 + 1
  (* use_dsp = "no" *) reg [21:0] m1sq;     // (M0+1)^2, fabric (11x11)
  reg [9:0]  mq;                            // M (10 bits; slow path: s < 512)
  reg [14:0] rcq;                           // {e, m} from rc_tab
  integer b;

  localparam S_IDLE=0, S_DLOOP=1, S_DFIN=2, S_VARI=3, S_VARI2=4, S_NORM=5,
             S_TAB=6, S_CORR=7, S_RCP=8, S_FIN=9, S_SQRT=10, S_SQRTF=11;
  reg [3:0] state;

  assign busy = (state != S_IDLE) | go;

  always @(posedge clk) begin
    if (!rst_n) begin
      state <= S_IDLE; sum_x <= 0; sum_x2 <= 0; done <= 0;
      mean <= 0; msq <= 0; inv_std <= 0; inv_m <= 0; inv_e <= 0; sq_idx <= 0;
    end else begin
      done <= 0;

      case (state)
        S_IDLE: if (go) begin                          // latch and scale the sums
          sum_x = {in_sum_ca, 5'b0};                   // sum(xq) = sum_ca<<5
          sum_x2 = in_sum_x2 <<< 10;                   // sum(xq^2)
          dR1 <= 0; dR2 <= 0; dQ1 <= 0; dQ2 <= 0;
          msign <= sum_x[27];
          dmag  <= sum_x[27] ? (~sum_x[27:0] + 1'b1) : sum_x[27:0];  // |sum_x|
          d_i   <= 41; state <= S_DLOOP;
        end
        S_DLOOP: begin                                 // radix-4 restoring division
          t2 = (dR2 << 2) | {(d_i    <= 40) ? sum_x2[d_i  ] : 1'b0,
                             (d_i-1  <= 40) ? sum_x2[d_i-1] : 1'b0};
          if      (t2 >= D3) begin t2 = t2 - D3; qd2 = 2'd3; end
          else if (t2 >= D2) begin t2 = t2 - D2; qd2 = 2'd2; end
          else if (t2 >= D1) begin t2 = t2 - D1; qd2 = 2'd1; end
          else                                   qd2 = 2'd0;
          dR2 <= t2[10:0];  dQ2 <= (dQ2 << 2) | {30'd0, qd2};
          t1 = (dR1 << 2) | {(d_i    <= 27) ? dmag[d_i  ] : 1'b0,
                             (d_i-1  <= 27) ? dmag[d_i-1] : 1'b0};
          if      (t1 >= D3) begin t1 = t1 - D3; qd1 = 2'd3; end
          else if (t1 >= D2) begin t1 = t1 - D2; qd1 = 2'd2; end
          else if (t1 >= D1) begin t1 = t1 - D1; qd1 = 2'd1; end
          else                                   qd1 = 2'd0;
          dR1 <= t1[10:0];  dQ1 <= (dQ1 << 2) | {16'd0, qd1};
          if (d_i <= 1) state <= S_DFIN; else d_i <= d_i - 2;
        end
        S_DFIN: begin
          msq  <= dQ2;
          mean <= msign ? -$signed({1'b0, dQ1}) : $signed({1'b0, dQ1});
          state <= S_VARI;
        end
        S_VARI: begin
          m2    <= $signed(mean) * $signed(mean);     // registered (DSP)
          state <= S_VARI2;
        end
        S_VARI2: begin
          sq_vtmp = $signed(msq) - m2;
          sq_v    <= (sq_vtmp < 35'sd17) ? 64'd17 : $unsigned(sq_vtmp);   // var, clamped >= 17
          state   <= S_NORM;
        end
        S_NORM: begin
          //  k = msb(var) >> 1 == msb(floor(sqrt(var))); var <= 2^30 -> bits 30..0
          kv = 5'd0;
          for (b = 0; b < 31; b = b + 1) if (sq_v[b]) kv = b[4:0];
          kq = kv >> 1;
          if (kq >= 4'd9) begin                          // FAST PATH (std >= 512)
            sh <= kq - 4'd9;
            vp <= sq_v[30:0] >> (2 * (kq - 4'd9));       // var' in [2^18, 2^20)
            state <= S_TAB;
          end else begin                                  // SLOW PATH: iterative sqrt
            sh <= 3'd0;
            sq_root <= 0; sq_idx <= 31; state <= S_SQRT;
          end
        end
        S_TAB: begin
          m0q   <= sq_tab[vp[19:8]];
          state <= S_CORR;
        end
        S_CORR: begin
          m1q   = {1'b0, m0q} + 11'd1;
          m1sq  = m1q * m1q;                              // fabric 11x11
          mq    <= (m1sq <= {2'b00, vp}) ? m1q[9:0] : m0q; // M = M0 or M0+1 (M <= 1023 always)
          state <= S_RCP;
        end
        S_SQRT: begin                                     // restoring floor-sqrt
          sq_msk = 64'd1 << (2*sq_idx);
          if (sq_v >= sq_root + sq_msk) begin
            sq_v    <= sq_v - (sq_root + sq_msk);
            sq_root <= (sq_root >> 1) + sq_msk;
          end else sq_root <= sq_root >> 1;
          if (sq_idx == 0) state <= S_SQRTF;
          else sq_idx <= sq_idx - 1;
        end
        S_SQRTF: begin
          //  slow path: s < 512 (no truncation by sigt); var >= 17 -> s >= 4
          mq    <= sigt((sq_root < 1) ? 30'd1 : sq_root[29:0]);
          state <= S_RCP;
        end
        S_RCP: begin
          rcq   <= rc_tab[mq];
          state <= S_FIN;
        end
        S_FIN: begin
          inv_m   <= rcq[9:0];
          inv_e   <= rcq[14:10] - {2'b00, sh};
          inv_std <= $signed({20'd0, rcq[9:0]}) <<< (rcq[14:10] - {2'b00, sh});
          done    <= 1'b1;
          state   <= S_IDLE;
        end
        default: state <= S_IDLE;
      endcase
    end
  end
`ifndef SYNTHESIS
  always @(posedge clk) if (rst_n && state == S_CORR && (m1sq <= {2'b00, vp}) && m0q == 10'd1023)
    $display("ERROR wl_ln_tail: correction would exceed 1023 (t=%0t)", $time);
`endif
endmodule
