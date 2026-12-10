// ============================================================================
//  wlcu_column.v -- a WLCU column (reference design, Sec. IV, Fig. 5): R
//  weight-loop WLCUs chained top to bottom, the PMACV FIFO that loops
//  partial sums back to the top between K-iterations, and the DATA ALIGNER
//  that turns the array's diagonal output order back into token-major rows.
//
//  Timing (input token at cycle x; L = 1 and OUT_LAG = 4 with the cascade
//  array of wlcu.v):
//    stage i sees the token at x + L*BP*i; inside a WLCU it sits in
//    PE(0,c) at +2+(BP-1-c); one row costs L cycles; so PE column c's
//    bottom output (last row of stage R-1) for that token is valid at
//        x + 2 + (BP-1-c) + L*(R*BP-1) + OUT_LAG      (wlcu.v contract)
//  DE-SKEW: delaying column c by c cycles aligns all BP columns of one
//  token at x + TB, TB = BP+1 + L*BP*R - L + OUT_LAG. Column c then holds
//  pair n_c = (m + BP-1-c) mod BP of token m (m = token index within the
//  pass).
//    * not the last pass -> the aligned vector goes to the PMACV FIFO AS IS
//      (column order): in the next pass token m meets the same columns
//      with the same n_c, so the FIFO entry re-enters unchanged.
//    * last pass -> ALIGNER: lane n <- column (m + BP-1 - n) mod BP.
//  TOP: the FIFO is read when the token arrives (registered BRAM read), the
//  vector is formed at x+2 (bias for the first pass, rotated the same way),
//  and column c receives it BP-1-c + PIN_LAG cycles later, that is PIN_LAG
//  cycles after the token sits in PE(0,c).
//  CONSTRAINT: a pass may not start its token m before pass p's token m was
//  pushed: pass period >= TB + 3 (wl_ctrl LOOP mode enforces WMIN).
// ============================================================================
`include "vit_wl_params.vh"

module wlcu_column #(
  parameter BP      = `WL_B,
  parameter R       = `WL_R,
  parameter FM_W    = `FM_W,
  parameter A_W     = `A_W,
  parameter PMACV_W = `PMACV_W,
  parameter FIFO_LG = 8,
  //  PE_ZH, SAT and L go to wlcu, whose DSP-cascade array fixes them at
  //  PE_ZH = 1 (weight with fm, chain input +3, output +4, 1 cycle per row),
  //  SAT = 0 and L = 1.
`ifdef WL_OLD_PE
  parameter PE_ZH   = 0,
`else
  parameter PE_ZH   = 1,
`endif
`ifdef REF_EXACT
  parameter SAT     = 1,
`else
  parameter SAT     = 0,
`endif
  parameter L       = PE_ZH ? 1 : 2,
  parameter PIN_LAG = PE_ZH ? 3 : 0,     // chain input after the token's fm
  parameter OUT_LAG = PE_ZH ? 4 : 2,     // PE output after the token's fm
  //  Weight chain (see wlcu.v): WCH = 1 -> the column's WLCUs form a register chain
  //  stage R-1 -> R-2 -> ... -> 0 (bottom-up = the floorplan's row order from the PS side);
  //  wch_tap = the bundle after stage TAP_ST, which feeds the next column's chain (wlcu_grid).
  parameter WCH     = 0,
  parameter NWE     = R,                  // write-enable bits in the bundle (C*R)
  parameter CIDX    = 0,                  // this column's index (its we bits = CIDX*R + i)
  parameter TAP_ST  = (R > 1) ? R-2 : 0,
  parameter WCHW    = NWE + 1 + $clog2(BP) + BP*A_W + BP
)(
  input  wire                        clk,
  input  wire                        rst_n,
  input  wire [R-1:0]                w_we_vec,
  input  wire                        w_bank,
  input  wire [$clog2(BP)-1:0]       w_row,
  input  wire [BP*A_W-1:0]           w_a_row_flat,
  input  wire [BP-1:0]               w_sf_row_flat,
  input  wire [WCHW-1:0]             wch_in,          // weight chain (WCH = 1)
  output wire [WCHW-1:0]             wch_tap,
  input  wire [BP*PMACV_W-1:0]       ext_bias1_flat,   // lane = output pair
  input  wire [BP*PMACV_W-1:0]       ext_bias2_flat,
  input  wire                        fm_valid,
  input  wire [R*BP*FM_W-1:0]        fm_slice_flat,
  input  wire                        pass_first,
  input  wire                        pass_last,
  input  wire                        fm_bank,
  output reg                         out_valid,
  output reg  [BP*PMACV_W-1:0]       out1_flat,
  output reg  [BP*PMACV_W-1:0]       out2_flat
);
  localparam LB        = $clog2(BP);
  localparam STAGE_LAT = L*BP;
  localparam DLY       = STAGE_LAT*(R-1);
  //  column 0's bottom output for an input token at x (see header), all
  //  columns aligned after the de-skew: x+2 + (BP-1) + L*(R*BP-1) + OUT_LAG
  localparam TB        = BP + 1 + L*BP*R - L + OUT_LAG;
  localparam VW        = 2*PMACV_W;                 // one column's pair

  // ---------------- stage input delays -----------------------------------
  //  No max_fanout (each tap feeds one register in its WLCU) -> pure delay chains that synthesis
  //  maps to SRL32 + output register.
  (* srl_style = "reg_srl_reg" *) reg [R*BP*FM_W-1:0] fm_dly [0:DLY];
  reg [DLY:0] vld_dly, bank_dly;
  integer s;
  always @(posedge clk) begin
    if (!rst_n) vld_dly <= {(DLY+1){1'b0}};
    else begin
      vld_dly[0] <= fm_valid;
      for (s = 1; s <= DLY; s = s + 1) vld_dly[s] <= vld_dly[s-1];
    end
    fm_dly[0]   <= fm_slice_flat;
    bank_dly[0] <= fm_bank;
    for (s = 1; s <= DLY; s = s + 1) begin
      fm_dly[s]   <= fm_dly[s-1];
      bank_dly[s] <= bank_dly[s-1];
    end
  end

  // ---------------- token index within the pass (mod BP) -----------------
  reg          pv_x, pb_x;
  reg [LB-1:0] m_prev;
  wire         pstart = fm_valid && !(pv_x && pb_x == fm_bank);
  wire [LB-1:0] m_now = pstart ? {LB{1'b0}} : m_prev + 1'b1;
  always @(posedge clk) begin
    if (!rst_n) begin pv_x <= 1'b0; pb_x <= 1'b0; m_prev <= {LB{1'b0}}; end
    else begin
      pv_x <= fm_valid; pb_x <= fm_bank;
      if (fm_valid) m_prev <= m_now;
    end
  end

  // ---------------- PMACV FIFO (aligned vectors, column order) -----------
  //  block RAM, registered read
  (* ram_style = "block" *) reg [BP*VW-1:0] fifo_mem [0:(1<<FIFO_LG)-1];
  reg  [FIFO_LG-1:0] fifo_wp, fifo_rp;
  reg  [BP*VW-1:0] fq;                              // read data, cycle x+1
  reg              f1, f2;                          // pass_first, x+1 / x+2
  reg  [LB-1:0]    m1;
  wire             pop = fm_valid && !pass_first;
  always @(posedge clk) begin
    if (pop) fq <= fifo_mem[fifo_rp];
    f1 <= pass_first;  m1 <= m_now;
  end

  //  top vector at x+2: FIFO entry, or the bias rotated into column order
  //  (column c carries pair (m + BP-1 - c) mod BP)
  reg [BP*VW-1:0] tv;
  integer cc;
  reg [LB-1:0] nsel;
  always @(posedge clk) begin
    for (cc = 0; cc < BP; cc = cc + 1) begin
      nsel = m1 + (BP-1) - cc;
      tv[cc*VW +: VW] <= f1 ? {ext_bias2_flat[nsel*PMACV_W +: PMACV_W],
                               ext_bias1_flat[nsel*PMACV_W +: PMACV_W]}
                            : fq[cc*VW +: VW];
    end
  end
  //  top skew: column c receives tv BP-1-c (+PIN_LAG) cycles later
  wire [BP*PMACV_W-1:0] top1, top2;
  genvar gc;
  generate
    for (gc = 0; gc < BP; gc = gc + 1) begin : G_TOP
      localparam integer DT = BP-1-gc + PIN_LAG;
      if (DT == 0) begin : D0
        assign top1[gc*PMACV_W +: PMACV_W] = tv[gc*VW +: PMACV_W];
        assign top2[gc*PMACV_W +: PMACV_W] = tv[gc*VW + PMACV_W +: PMACV_W];
      end else begin : DN
        reg [VW-1:0] sh [1:DT];
        integer d;
        always @(posedge clk) begin
          sh[1] <= tv[gc*VW +: VW];
          for (d = 2; d <= DT; d = d + 1) sh[d] <= sh[d-1];
        end
        assign top1[gc*PMACV_W +: PMACV_W] = sh[DT][0 +: PMACV_W];
        assign top2[gc*PMACV_W +: PMACV_W] = sh[DT][PMACV_W +: PMACV_W];
      end
    end
  endgenerate

  // ---------------- the R chained weight-loop WLCUs ----------------------
  wire [WCHW-1:0]       st_wch [0:R-1];             // each stage's forwarded bundle
  assign wch_tap = st_wch[TAP_ST];
  wire [BP*PMACV_W-1:0] st_out1 [0:R-1];
  wire [BP*PMACV_W-1:0] st_out2 [0:R-1];
  genvar i;
  generate
    for (i = 0; i < R; i = i + 1) begin : G_ST
      wire [BP*FM_W-1:0] fm_i;
      wire               vld_i, bank_i;
      if (i == 0) begin : TAP0
        assign fm_i   = fm_slice_flat[0 +: BP*FM_W];
        assign vld_i  = fm_valid;
        assign bank_i = fm_bank;
      end else begin : TAPI
        assign fm_i   = fm_dly[STAGE_LAT*i - 1][i*BP*FM_W +: BP*FM_W];
        assign vld_i  = vld_dly[STAGE_LAT*i - 1];
        assign bank_i = bank_dly[STAGE_LAT*i - 1];
      end
      wire [BP*PMACV_W-1:0] b1_i, b2_i;
      if (i == 0) begin : B0
        assign b1_i = top1;
        assign b2_i = top2;
      end else begin : BI
        assign b1_i = st_out1[i-1];
        assign b2_i = st_out2[i-1];
      end
      wire [WCHW-1:0] wch_i;
      if (i == R-1) begin : WCH_IN0
        assign wch_i = wch_in;
      end else begin : WCH_INI
        assign wch_i = st_wch[i+1];
      end
      wlcu #(.BP(BP), .FM_W(FM_W), .A_W(A_W), .PMACV_W(PMACV_W),
                .PE_ZH(PE_ZH), .SAT(SAT), .L(L),
                .WCH(WCH), .NWE(NWE), .WE_IDX(CIDX*R + i), .WCHW(WCHW)) u_wlcu (
        .clk(clk), .rst_n(rst_n),
        .w_we(w_we_vec[i]), .w_bank(w_bank), .w_row(w_row),
        .w_a_row_flat(w_a_row_flat), .w_sf_row_flat(w_sf_row_flat),
        .wch_in(wch_i), .wch_out(st_wch[i]),
        .bias1_flat(b1_i), .bias2_flat(b2_i),
        .fm_valid(vld_i), .fm_row_flat(fm_i), .fm_bank(bank_i),
        .out1_flat(st_out1[i]), .out2_flat(st_out2[i])
      );
    end
  endgenerate

  // ---------------- bottom de-skew: column c delayed c cycles ------------
  wire [BP*VW-1:0] av;                               // aligned at x + TB
  generate
    for (gc = 0; gc < BP; gc = gc + 1) begin : G_BOT
      wire [VW-1:0] bv = {st_out2[R-1][gc*PMACV_W +: PMACV_W],
                          st_out1[R-1][gc*PMACV_W +: PMACV_W]};
      if (gc == 0) begin : D0
        assign av[gc*VW +: VW] = bv;
      end else begin : DN
        reg [VW-1:0] sh [1:gc];
        integer d;
        always @(posedge clk) begin
          sh[1] <= bv;
          for (d = 2; d <= gc; d = d + 1) sh[d] <= sh[d-1];
        end
        assign av[gc*VW +: VW] = sh[gc];
      end
    end
  endgenerate

  //  token sideband {valid, last, m} delayed TB cycles -> aligned with av
  reg [TB:1] sb_v, sb_l;
  reg [LB-1:0] sb_m [1:TB];
  always @(posedge clk) begin
    if (!rst_n) sb_v <= {TB{1'b0}};
    else begin
      sb_v[1] <= fm_valid;
      for (s = 2; s <= TB; s = s + 1) sb_v[s] <= sb_v[s-1];
    end
    sb_l[1] <= pass_last;  sb_m[1] <= m_now;
    for (s = 2; s <= TB; s = s + 1) begin
      sb_l[s] <= sb_l[s-1];  sb_m[s] <= sb_m[s-1];
    end
  end
  wire          a_v = sb_v[TB];
  wire          a_l = sb_l[TB];
  wire [LB-1:0] a_m = sb_m[TB];

  // ---------------- FIFO push / pop pointers ------------------------------
  always @(posedge clk) begin
    if (!rst_n) begin
      fifo_wp <= {FIFO_LG{1'b0}};
      fifo_rp <= {FIFO_LG{1'b0}};
    end else begin
      if (a_v && !a_l) begin
        fifo_mem[fifo_wp] <= av;
        fifo_wp <= fifo_wp + 1'b1;
      end
      if (pop) fifo_rp <= fifo_rp + 1'b1;
    end
  end

  // ---------------- data aligner: diagonal -> token-major lanes ----------
  integer ln;
  reg [LB-1:0] csel;
  always @(posedge clk) begin
    if (!rst_n) out_valid <= 1'b0;
    else        out_valid <= a_v && a_l;
    for (ln = 0; ln < BP; ln = ln + 1) begin
      csel = a_m + (BP-1) - ln;
      out1_flat[ln*PMACV_W +: PMACV_W] <= av[csel*VW +: PMACV_W];
      out2_flat[ln*PMACV_W +: PMACV_W] <= av[csel*VW + PMACV_W +: PMACV_W];
    end
  end

`ifndef SYNTHESIS
  always @(posedge clk) if (rst_n && pop && (fifo_rp == fifo_wp))
    $display("ERROR wlcu_column: PMACV FIFO underflow -- pass period < TB+3 (t=%0t)", $time);
`endif
endmodule
