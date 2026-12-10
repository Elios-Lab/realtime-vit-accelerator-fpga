// ============================================================================
//  tb_dsp_cascade.v -- unit test of the DSP cascade: an 8-long cascade of the
//  DSP48E2 primitive (dsp_cascade_prim, unisims) against the behavioural body
//  (dsp_cascade_beh) and against an integer reference of the packed arithmetic.
//  Random packed weights on A and D, random bank select every cycle, random
//  FM, -128 corners; rows skewed one cycle apart like the array.
//  PASS = every cycle: prim P == beh P at every row, and the bottom split
//  (hi = P[47:18] + P[17], lo = sext18(P[17:0]) + 1) == the exact two dot
//  products of the 8 rows.
// ============================================================================
`timescale 1ns/1ps
module tb_dsp_cascade;
  localparam N = 8, NCYC = 20000;
  reg clk = 0, rst_n = 0;
  always #1 clk = ~clk;

  reg  signed [26:0] a [0:N-1], d [0:N-1];
  reg                sel [0:N-1];
  reg  signed [7:0]  b [0:N-1];
  wire [47:0] pc_p [0:N-1], pc_b [0:N-1], p_p [0:N-1], p_b [0:N-1];

  genvar r;
  generate for (r = 0; r < N; r = r + 1) begin : G
    dsp_cascade_prim #(.TOP(r == 0)) up (.clk(clk), .rst_n(rst_n), .a(a[r]), .d(d[r]),
      .sel(sel[r]), .b(b[r]), .pcin(r == 0 ? 48'd0 : pc_p[r-1]), .pcout(pc_p[r]), .p(p_p[r]));
    dsp_cascade_beh  #(.TOP(r == 0)) ub (.clk(clk), .rst_n(rst_n), .a(a[r]), .d(d[r]),
      .sel(sel[r]), .b(b[r]), .pcin(r == 0 ? 48'd0 : pc_b[r-1]), .pcout(pc_b[r]), .p(p_b[r]));
  end endgenerate

  //  token stream: token m enters row r at cycle m + r; per token keep the
  //  weights/fm it used in every row so the reference can be formed
  reg signed [7:0] tw1 [0:NCYC+N][0:N-1], tw2 [0:NCYC+N][0:N-1], tfm [0:NCYC+N][0:N-1];
  integer cyc, k, m, errs_pb, errs_ref, checked;
  reg signed [7:0] w1a, w2a, w1d, w2d, f;
  function signed [7:0] rnd8; input dummy; integer q; begin
    q = $random % 10;
    rnd8 = (q == 0) ? -8'sd128 : (q == 1) ? 8'sd127 : $random; end endfunction

  reg signed [47:0] pb, s_hi, s_lo, e_hi, e_lo;
  reg signed [17:0] lo18;
  initial begin
    errs_pb = 0; errs_ref = 0; checked = 0;
    for (k = 0; k < N; k = k + 1) begin a[k] = 0; d[k] = 0; sel[k] = 0; b[k] = 0; end
    repeat (5) @(posedge clk);
    rst_n = 1;
    #200;                                       // glbl GSR (100 ns) released
    for (cyc = 0; cyc < NCYC + N + 6; cyc = cyc + 1) begin
      @(negedge clk);
      for (k = 0; k < N; k = k + 1) begin
        m = cyc - k;                              // token in row k this cycle
        if (m >= 0 && m < NCYC) begin
          w1a = rnd8(0); w2a = rnd8(0); w1d = rnd8(0); w2d = rnd8(0); f = rnd8(0);
          a[k] = (w1a <<< 18) + w2a;  d[k] = (w1d <<< 18) + w2d;
          sel[k] = $random;  b[k] = f;
          tw1[m][k] = sel[k] ? w1d : w1a;  tw2[m][k] = sel[k] ? w2d : w2a;  tfm[m][k] = f;
        end else begin
          a[k] = 0; d[k] = 0; sel[k] = 0; b[k] = 0;
        end
      end
      //  check: token m's bottom P (row N-1) is valid 3 cycles after it
      //  entered row N-1, i.e. sampled here for m = cyc - (N-1) - 3
      m = cyc - (N - 1) - 3;
      for (k = 0; k < N; k = k + 1)
        if (p_p[k] !== p_b[k]) begin
          errs_pb = errs_pb + 1;
          if (errs_pb <= 5) $display("PRIM!=BEH cyc %0d row %0d: %h vs %h", cyc, k, p_p[k], p_b[k]);
        end
      if (m >= 0 && m < NCYC) begin
        pb = p_p[N-1];
        lo18 = pb[17:0];
        s_hi = $signed(pb[47:18]) + $signed({1'b0, pb[17]});   // keep the sum SIGNED
        s_lo = lo18 + 1;
        e_hi = 0; e_lo = 0;
        for (k = 0; k < N; k = k + 1) begin
          e_hi = e_hi + tw1[m][k] * tfm[m][k];
          e_lo = e_lo + tw2[m][k] * tfm[m][k];
        end
        checked = checked + 1;
        if (s_hi !== e_hi || s_lo !== e_lo) begin
          errs_ref = errs_ref + 1;
          if (errs_ref <= 8) begin
            $display("REF mismatch token %0d: hi %0d/%0d lo %0d/%0d  P=%h", m, s_hi, e_hi, s_lo, e_lo, pb);
            for (k = 0; k < N; k = k + 1) $display("    row %0d w1 %0d w2 %0d fm %0d", k, tw1[m][k], tw2[m][k], tfm[m][k]);
          end
        end
      end
    end
    $display("tb_dsp_cascade: %0d tokens checked | prim vs beh mismatches %0d | split vs exact mismatches %0d",
             checked, errs_pb, errs_ref);
    if (checked == NCYC && errs_pb == 0 && errs_ref == 0) $display("RESULT: PASS");
    else $display("RESULT: FAIL");
    $finish;
  end
endmodule
