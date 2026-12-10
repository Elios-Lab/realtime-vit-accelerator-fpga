// ============================================================================
//  wlcu.v -- Weight-Loop Computing Unit (WLCU): a BP x BP PE array with a
//  looping local weight RAM (reference design, Sec. II-B, III, Fig. 1(b), 4,
//  5(b)).
//
//    * Local weight RAM: 2 banks x BP words; word a holds one element per PE
//      row (the weights are reorganized along the anti-diagonal direction,
//      concatenated and stored at the same address); the words are read IN A
//      LOOP, one per cycle, split, and each element broadcast to its PE row.
//    * FM: element k of a token enters row k at the RIGHT (PE column BP-1)
//      and shifts LEFT one PE per cycle through the PEs' FM registers; row k
//      is delayed L*k cycles (L = PE latency per row).
//    * PMACV: down each PE column (adder chain), one row per L cycles.
//    * Block switching without bubbles (Fig. 5(b)): while a row still holds
//      old-pass tokens, new-pass tokens already enter it; both banks are read
//      every cycle (dual-port local weight RAM) and each PE takes the word of
//      its own token's bank.
//
//  WEIGHT WORD FORMAT (host-side re-organization, as in the reference
//  design): with the per-row latency L (1 for the DSP-cascade array), word
//  a, lane k (PE row k) holds the packed DI8MAC pair of weight-matrix row k
//  and output pair
//      n = (a - L*k) mod BP.
//  Why: token m reaches PE(0,c) at s+m+(BP-1-c) and its PMACV for pair
//  n = (m+BP-1-c) mod BP then visits PE(k,c) L*k cycles later; a single
//  address A(t) = (t - s) mod BP therefore feeds every row its own element.
//
//  OUTPUT ORDER (the reason for the data aligner): every cycle, all BP
//  PE columns emit the SAME pair index n for BP DIFFERENT tokens. The column
//  (wlcu_column) de-skews and rotates that back to token-major rows.
//
//  Timing contract: an input token is registered once here (fm_in_q) so the
//  bank address counters see the pass start two cycles before token 0 sits
//  in PE(0,BP-1) -- the synchronous RAM read and the weight-word register
//  need exactly that lead. The token sits in PE(0,c) at input cycle
//  x + 2 + (BP-1-c). The row hop is L=1 (anti-diagonal slope 1). The top
//  PMACV (bias*_flat) for PE(0,c) is presented 3 cycles after the token
//  sits in PE(0,c) (wlcu_column applies this lag), and the bottom output
//  follows 4 cycles after the token sits in the last PE row.
// ============================================================================
`include "vit_wl_params.vh"
`ifdef REF_EXACT
  `define WL_CASC_DEF 0
`elsif PE_OLD
  `define WL_CASC_DEF 0
`else
  `define WL_CASC_DEF 1
`endif
//  WREP = number of copies of the THIS-cycle weight words (wq0_d / wq1_d)
//  feeding the DSP A/D ports, one copy per group of BP/WREP PE columns. The
//  cascade puts each PE column vertically in a DSP column, so the per-row
//  weight broadcast (fanout BP) runs on long vertical wires; the copies
//  split that fanout. Copies are loaded in the SAME cycle from the same
//  wq0/wq1 -> identical values, identical cycles (no latency).
//  vit_wl_params.vh sets WL_WREP; 4 applies when it is not defined.
`ifndef WL_WREP
  `define WL_WREP 4
`endif

module wlcu #(
  parameter BP      = `WL_B,
  parameter FM_W    = `FM_W,
  parameter A_W     = `A_W,
  parameter PMACV_W = `PMACV_W,
  //  PE_ZH, SAT and L are fixed by the DSP-cascade array (see the check
  //  below): PE_ZH = 1 (weight WITH fm, chain input 3 cycles later, 1 cycle
  //  per row), SAT = 0, L = 1.
  parameter PE_ZH   = 1,
  parameter SAT     = 0,                 // 0: no saturation (wrapping PMACV)
  parameter L       = PE_ZH ? 1 : 2,     // row hop (cycles per PE row)
  parameter CASC    = `WL_CASC_DEF,      // 1 = DSP-cascade array (see below)
  parameter WREP    = `WL_WREP,          // weight-word copies
  //  Pipelined WEIGHT CHAIN. WCH = 1 -> the weight-write bundle arrives on wch_in, is registered
  //  HERE (inside this WLCU's pblock), used for the local write, and forwarded on wch_out to the
  //  next WLCU of the chain. It takes the place of a die-wide 1-to-8 broadcast of the 432-bit
  //  weight row. The w_* ports are unused then.
  parameter WCH     = 0,
  parameter NWE     = 1,                 // write-enable bits carried by the chain (C*R)
  parameter WE_IDX  = 0,                 // this WLCU's bit in that vector
  parameter WCHW    = NWE + 1 + $clog2(BP) + BP*A_W + BP
)(
  input  wire                       clk,
  input  wire                       rst_n,
  // ---- local weight RAM write: word w_row (anti-diagonal format) ----
  input  wire                       w_we,
  input  wire                       w_bank,
  input  wire [$clog2(BP)-1:0]      w_row,
  input  wire [BP*A_W-1:0]          w_a_row_flat,    // lane k = PE row k
  input  wire [BP-1:0]              w_sf_row_flat,
  // ---- weight chain (WCH = 1): {we[NWE], bank, row, sf[BP], a[BP*A_W]} (MSB..LSB) ----
  input  wire [WCHW-1:0]            wch_in,
  output wire [WCHW-1:0]            wch_out,
  // ---- top-of-column PMACV, per PE column (see timing contract) ----
  input  wire [BP*PMACV_W-1:0]      bias1_flat,
  input  wire [BP*PMACV_W-1:0]      bias2_flat,
  // ---- token stream ----
  input  wire                       fm_valid,
  input  wire [BP*FM_W-1:0]         fm_row_flat,     // element k for PE row k
  input  wire                       fm_bank,         // token's weight bank
  // ---- bottom of each PE column ----
  output reg  [BP*PMACV_W-1:0]      out1_flat,
  output reg  [BP*PMACV_W-1:0]      out2_flat
);
  localparam LB   = $clog2(BP);
  localparam WW   = A_W + 1;                 // {SF, A} per lane
  localparam ROWW = BP*WW;
  //  CASC = 1 -> every PE is one DSP48E2 in an 8-long PCIN cascade
  //  (dsp_cascade), 2-bank select in the DSP pre-adder, and the two lanes
  //  split once per cascade at the column bottom. The cascade array is the
  //  only PE array in this file, so CASC has to be 1.
  localparam CL = 8;                         // PEs per DSP cascade (exactness bound)
  initial if (CASC && (BP != 2*CL || !PE_ZH || L != 1 || SAT != 0 || A_W != 26)) begin
    $display("FATAL wlcu: CASC needs BP=16, PE_ZH=1, L=1, SAT=0, A_W=26");
    $finish;
  end
  //  packed word {SF, A1<<17 | A2} (di8mac_pack) -> w1*2^18 + w2 (27 b)
  function [26:0] casc_word;
    input [A_W-1:0] aw;
    input           sf;
    reg signed [9:0] a1, a2, w1, w2;
    begin
      a1 = {aw[A_W-1], aw[A_W-1:17]};        // 9-bit A1 field, sign-extended
      a2 = {1'b0, aw[8:0]};                  // A2 in [0,128]
      w1 = sf ? -a1 : a1;
      w2 = sf ? -a2 : a2;
      casc_word = {w1[8:0], 18'd0} + {{17{w2[9]}}, w2};
    end
  endfunction

  // ---------------- weight-chain hop register (or the direct ports) --------
  wire                 we_l, bank_l;
  wire [LB-1:0]        row_l;
  wire [BP*A_W-1:0]    a_l;
  wire [BP-1:0]        sf_l;
  generate
    if (WCH) begin : G_WCH
      reg [WCHW-1:0] wch_q;
      always @(posedge clk) begin
        wch_q <= wch_in;
        if (!rst_n) wch_q[WCHW-1 -: NWE] <= {NWE{1'b0}};   // no phantom writes out of reset
      end
      assign wch_out = wch_q;
      assign a_l    = wch_q[0 +: BP*A_W];
      assign sf_l   = wch_q[BP*A_W +: BP];
      assign row_l  = wch_q[BP*A_W + BP +: LB];
      assign bank_l = wch_q[BP*A_W + BP + LB];
      assign we_l   = wch_q[BP*A_W + BP + LB + 1 + WE_IDX];
    end else begin : G_WDIRECT
      assign wch_out = {WCHW{1'b0}};
      assign a_l    = w_a_row_flat;
      assign sf_l   = w_sf_row_flat;
      assign row_l  = w_row;
      assign bank_l = w_bank;
      assign we_l   = w_we;
    end
  endgenerate

  // ---------------- local weight RAM: 2 banks, 1 write + 1 read each ------
  reg [ROWW-1:0] wram0 [0:BP-1];
  reg [ROWW-1:0] wram1 [0:BP-1];
  reg [ROWW-1:0] wword;
  integer j;
  always @(*) begin
    for (j = 0; j < BP; j = j + 1) begin
      if (CASC)
        wword[j*WW +: WW] = casc_word(a_l[j*A_W +: A_W], sf_l[j]);
      else begin
        wword[j*WW +: A_W] = a_l[j*A_W +: A_W];
        wword[j*WW + A_W]  = sf_l[j];
      end
    end
  end

  // ---------------- per-bank loop address (2-cycle lead) ------------------
  reg            vld_x, bank_x;              // previous raw input
  wire           st0 = fm_valid && !fm_bank && !(vld_x && !bank_x);
  wire           st1 = fm_valid &&  fm_bank && !(vld_x &&  bank_x);
  reg  [LB-1:0]  cnt0, cnt1;
  wire [LB-1:0]  ra0 = st0 ? {LB{1'b0}} : cnt0;
  wire [LB-1:0]  ra1 = st1 ? {LB{1'b0}} : cnt1;
  reg  [ROWW-1:0] wq0, wq1;                  // word for the NEXT cycle's use
  reg  [ROWW-1:0] wq0_d, wq1_d;              // word for THIS cycle
  always @(posedge clk) begin
    if (we_l && !bank_l) wram0[row_l] <= wword;
    if (we_l &&  bank_l) wram1[row_l] <= wword;
    wq0  <= wram0[ra0];
    wq1  <= wram1[ra1];
    wq0_d <= wq0;
    wq1_d <= wq1;
    cnt0 <= ra0 + 1'b1;
    cnt1 <= ra1 + 1'b1;
    if (!rst_n) begin vld_x <= 1'b0; bank_x <= 1'b0; end
    else begin vld_x <= fm_valid; bank_x <= fm_bank; end
  end

  //  WREP copies of wq0_d / wq1_d for the cascade array (see the WL_WREP
  //  note above). KEEP stops synthesis from merging the equivalent registers
  //  back into one.
  localparam GC = BP / WREP;                 // PE columns per copy
  initial if (CASC && (WREP < 1 || BP % WREP != 0)) begin
    $display("FATAL wlcu: WREP=%0d must divide BP=%0d", WREP, BP);
    $finish;
  end
  (* keep = "true" *) reg [ROWW-1:0] wq0_g [0:WREP-1];
  (* keep = "true" *) reg [ROWW-1:0] wq1_g [0:WREP-1];
  integer gq;
  always @(posedge clk)
    for (gq = 0; gq < WREP; gq = gq + 1) begin
      wq0_g[gq] <= wq0;
      wq1_g[gq] <= wq1;
    end

  // ---------------- input register + per-row skew (L*k) -------------------
  localparam SK = L*(BP-1);
  reg [BP*FM_W-1:0] fm_in_q;
  reg               v_in_q, b_in_q;
  (* max_fanout = 16 *) reg [BP*FM_W-1:0] sk_fm [1:SK];
  reg [SK:1]        sk_v, sk_b;
  integer s;
  always @(posedge clk) begin
    if (!rst_n) begin
      v_in_q <= 1'b0; sk_v <= {SK{1'b0}};
    end else begin
      v_in_q <= fm_valid;
      sk_v[1] <= v_in_q;
      for (s = 2; s <= SK; s = s + 1) sk_v[s] <= sk_v[s-1];
    end
    fm_in_q  <= fm_row_flat;
    b_in_q   <= fm_bank;
    sk_fm[1] <= fm_in_q;
    sk_b[1]  <= b_in_q;
    for (s = 2; s <= SK; s = s + 1) begin
      sk_fm[s] <= sk_fm[s-1];
      sk_b[s]  <= sk_b[s-1];
    end
  end
  //  row k input: element k delayed L*k (row 0 = the input register itself)
  wire [FM_W-1:0] rin_fm [0:BP-1];
  wire            rin_b  [0:BP-1];
  genvar gk;
  generate
    for (gk = 0; gk < BP; gk = gk + 1) begin : G_RIN
      if (gk == 0) begin : R0
        assign rin_fm[gk] = fm_in_q[0 +: FM_W];
        assign rin_b[gk]  = b_in_q;
      end else begin : RK
        assign rin_fm[gk] = sk_fm[L*gk][gk*FM_W +: FM_W];
        assign rin_b[gk]  = sk_b[L*gk];
      end
    end
  endgenerate

  // ---------------- PE array: FM shifts right -> left ---------------------
  wire [BP*BP*PMACV_W-1:0] ch1_flat, ch2_flat;
  wire [BP*BP*48-1:0]      pc_flat, pp_flat;      // CASC: PCOUT / P per PE
  genvar r, c;
  generate
    for (r = 0; r < BP; r = r + 1) begin : G_ROW
      //  FM register chain of this row (fr[c] = FM register of PE(r,c)) and
      //  the bank tag riding with it
      reg [FM_W-1:0] fr [0:BP-1];
      reg            fb [0:BP-1];
      integer q;
      always @(posedge clk) begin
        fr[BP-1] <= rin_fm[r];
        fb[BP-1] <= rin_b[r];
        for (q = 0; q < BP-1; q = q + 1) begin
          fr[q] <= fr[q+1];
          fb[q] <= fb[q+1];
        end
      end
      for (c = 0; c < BP; c = c + 1) begin : G_COL
        //  Weight for the token that sits here NOW: the DSP input register
        //  takes weight and fm together. The cascade PE below reads its
        //  weight words from wq0_g / wq1_g and selects the bank with fb[c].
        wire           nb   = PE_ZH ? fb[c] : ((c == BP-1) ? rin_b[r] : fb[c+1]);
        wire [WW-1:0]  w0   = PE_ZH ? wq0_d[r*WW +: WW] : wq0[r*WW +: WW];
        wire [WW-1:0]  w1   = PE_ZH ? wq1_d[r*WW +: WW] : wq1[r*WW +: WW];
        wire [WW-1:0]  wsel = nb ? w1 : w0;
        wire signed [PMACV_W-1:0] in1, in2;
        if (r == 0) begin : TOP
          assign in1 = bias1_flat[c*PMACV_W +: PMACV_W];
          assign in2 = bias2_flat[c*PMACV_W +: PMACV_W];
        end else begin : MID
          assign in1 = ch1_flat[((r-1)*BP+c)*PMACV_W +: PMACV_W];
          assign in2 = ch2_flat[((r-1)*BP+c)*PMACV_W +: PMACV_W];
        end
        if (CASC) begin : CS
          //  row r of column c; cascades = rows [0..7], [8..15]
          dsp_cascade #(.TOP((r % CL) == 0)) u_pe (
            .clk(clk), .rst_n(rst_n),
            .a(wq0_g[c/GC][r*WW +: 27]), .d(wq1_g[c/GC][r*WW +: 27]), .sel(fb[c]),
            .b(fr[c]),
            .pcin(((r % CL) == 0) ? 48'd0 : pc_flat[((r-1)*BP+c)*48 +: 48]),
            .pcout(pc_flat[(r*BP+c)*48 +: 48]),
            .p(pp_flat[(r*BP+c)*48 +: 48]));
        end
      end
    end
  endgenerate

  // ---------------- CASC: per-column split + accumulate -----------------
  //  Token at PE(0,c) in cycle t0 (inputs presented). Row r's P is visible
  //  in cycle t0+r+3: P7 at t0+10, P15 at t0+18. The top PMACV (bias) is
  //  visible at t0+3 (the timing contract in the header). Then
  //    S   = bias  + split(P7)    computed t0+10 (bias delayed 7 cycles)
  //    out = S     + split(P15)   computed t0+18 (S delayed 7 more), registered
  //  -> out visible at t0+19 (PE row 15 output at +4, as in the header).
  //  split: hi = P[47:18] + P[17],  lo = sext18(P[17:0]) + 1  (the -1 injected
  //  at each cascade top). All sums mod 2^PMACV_W in UNSIGNED W-bit
  //  arithmetic = a wrapping PMACV (no signed/unsigned mixing).
  localparam W = PMACV_W;
  wire [BP*W-1:0] c_out1, c_out2;
  genvar gs;
  generate
    if (CASC) begin : G_SPLIT
      for (gs = 0; gs < BP; gs = gs + 1) begin : G_SC
        wire [47:0] p7  = pp_flat[((CL-1)*BP+gs)*48 +: 48];
        wire [47:0] p15 = pp_flat[((BP-1)*BP+gs)*48 +: 48];
        //  delay lines without reset (SRL); INIT 0 for clean simulation
        reg [W-1:0] bd1 [1:7], bd2 [1:7];        // bias -> t0+10
        reg [W-1:0] sd1 [0:7], sd2 [0:7];        // S (reg 0) -> t0+18
        reg [W-1:0] o1_r, o2_r;
        integer q;
        initial begin
          for (q = 1; q <= 7; q = q + 1) begin bd1[q] = 0; bd2[q] = 0; end
          for (q = 0; q <= 7; q = q + 1) begin sd1[q] = 0; sd2[q] = 0; end
        end
        always @(posedge clk) begin
          bd1[1] <= bias1_flat[gs*W +: W];
          bd2[1] <= bias2_flat[gs*W +: W];
          for (q = 2; q <= 7; q = q + 1) begin bd1[q] <= bd1[q-1]; bd2[q] <= bd2[q-1]; end
          sd1[0] <= bd1[7] + p7[18 +: W] + {{(W-1){1'b0}}, p7[17]};
          sd2[0] <= bd2[7] + {{(W-18){p7[17]}}, p7[17:0]} + {{(W-1){1'b0}}, 1'b1};
          for (q = 1; q <= 7; q = q + 1) begin sd1[q] <= sd1[q-1]; sd2[q] <= sd2[q-1]; end
        end
        always @(posedge clk) begin
          //  datapath register, no reset (consumed only under the valid pipe)
            o1_r <= sd1[7] + p15[18 +: W] + {{(W-1){1'b0}}, p15[17]};
            o2_r <= sd2[7] + {{(W-18){p15[17]}}, p15[17:0]} + {{(W-1){1'b0}}, 1'b1};
        end
        assign c_out1[gs*W +: W] = o1_r;
        assign c_out2[gs*W +: W] = o2_r;
      end
    end
  endgenerate

  integer oc;
  always @* begin
    for (oc = 0; oc < BP; oc = oc + 1) begin
      if (CASC) begin
        out1_flat[oc*PMACV_W +: PMACV_W] = c_out1[oc*W +: W];
        out2_flat[oc*PMACV_W +: PMACV_W] = c_out2[oc*W +: W];
      end else begin
        out1_flat[oc*PMACV_W +: PMACV_W] = ch1_flat[((BP-1)*BP+oc)*PMACV_W +: PMACV_W];
        out2_flat[oc*PMACV_W +: PMACV_W] = ch2_flat[((BP-1)*BP+oc)*PMACV_W +: PMACV_W];
      end
    end
  end
endmodule
