// ============================================================================
//  dsp_cascade.v -- one PE of the DSP-cascade array. The whole PE is one
//  DSP48E2; nothing in fabric.
//
//    P = AD * B + (TOP ? -1 : PCIN)        AD = sel ? D : A   (pre-adder,
//                                          dynamic INMODE = the 2-bank select)
//    A, D : packed weight pair w1*2^18 + w2 (27-bit signed, bank 0 / bank 1)
//    B    : the int8 FM element
//    TOP  : first DSP of an 8-long cascade; injects the constant -1 (RND)
//           that keeps the 18-bit low lane in range.
//
//  Pipeline (identical in both bodies): a/d/b/sel registered at edge 0
//  (AREG=DREG=INMODEREG=1, B1), AD and B2 at edge 1 (ADREG=1, BREG=2), P at
//  edge 2 (MREG=0, PREG=1)  =>  P valid 3 cycles after the inputs; a cascade
//  advances one row per cycle (row r+1's inputs one cycle after row r's).
//  MREG=0: the multiply goes straight to PREG.
//
//  pcout feeds ONLY the next DSP's PCIN (dedicated cascade wire); p is the
//  same value on the fabric P port, read only at the bottom of a cascade.
//
//  Two bodies, ONE module name:
//    default            behavioural (fast simulation of 2048 PEs)
//    -d DSP_PRIM    the DSP48E2 primitive (synthesis; also simulated in
//                       sim/tb_dsp_cascade.v against the behavioural body)
// ============================================================================
module dsp_cascade #(
  parameter TOP = 0
)(
  input  wire               clk,
  input  wire               rst_n,
  input  wire signed [26:0] a,
  input  wire signed [26:0] d,
  input  wire               sel,       // 0: A (bank 0), 1: D (bank 1)
  input  wire signed [7:0]  b,
  input  wire        [47:0] pcin,
  output wire        [47:0] pcout,     // cascade only (to the next PCIN)
  output wire        [47:0] p          // fabric copy (used at cascade bottoms)
);
`ifdef DSP_PRIM
  dsp_cascade_prim #(.TOP(TOP)) u (.clk(clk), .rst_n(rst_n), .a(a), .d(d), .sel(sel),
                                .b(b), .pcin(pcin), .pcout(pcout), .p(p));
`else
  dsp_cascade_beh  #(.TOP(TOP)) u (.clk(clk), .rst_n(rst_n), .a(a), .d(d), .sel(sel),
                                .b(b), .pcin(pcin), .pcout(pcout), .p(p));
`endif
endmodule

module dsp_cascade_beh #(
  parameter TOP = 0
)(
  input  wire               clk,
  input  wire               rst_n,
  input  wire signed [26:0] a,
  input  wire signed [26:0] d,
  input  wire               sel,
  input  wire signed [7:0]  b,
  input  wire        [47:0] pcin,
  output wire        [47:0] pcout,     // cascade only (to the next PCIN)
  output wire        [47:0] p          // fabric copy (used at cascade bottoms)
);
  reg signed [26:0] a_r, d_r, ad_r;
  reg               sel_r;
  reg signed [7:0]  b1_r, b2_r;
  reg signed [47:0] p_r;
  wire signed [47:0] zin = TOP ? -48'sd1 : $signed(pcin);
  //  no reset (mirrors dsp_cascade_prim, whose RST pins are tied low)
  always @(posedge clk) begin
      a_r  <= a;  d_r <= d;  sel_r <= sel;  b1_r <= b;
      ad_r <= sel_r ? d_r : a_r;
      b2_r <= b1_r;
      p_r  <= ad_r * b2_r + zin;
  end
  assign pcout = p_r;
  assign p     = p_r;
endmodule

module dsp_cascade_prim #(
  parameter TOP = 0
)(
  input  wire               clk,
  input  wire               rst_n,
  input  wire signed [26:0] a,
  input  wire signed [26:0] d,
  input  wire               sel,
  input  wire signed [7:0]  b,
  input  wire        [47:0] pcin,
  output wire        [47:0] pcout,     // cascade only (to the next PCIN)
  output wire        [47:0] p          // fabric copy (used at cascade bottoms)
);
  //  INMODE: [1]=1 gates A, [2]=1 enables D, [3]=0 add, [0]=0 A2, [4]=0 B2
  wire [4:0] inmode = sel ? 5'b00110 : 5'b00000;
  //  OPMODE {W[8:7], Z[6:4], Y[3:2], X[1:0]}: X=Y=M; TOP: W=RND(-1), Z=0;
  //  others: W=0, Z=PCIN
  localparam [8:0] OPM = TOP ? 9'b10_000_01_01 : 9'b00_001_01_01;
  //  No reset on the array DSPs. Every pipeline register (A/D/AD/B/P) is overwritten each cycle
  //  by the streamed operands, so a reset has no functional effect. Driving the ten RST pins of
  //  every array DSP from ~rst_n would add one 20.5k-pin net across the whole die.
  //  UG949: no reset on DSP/datapath registers.
  wire rst = 1'b0;
  DSP48E2 #(
    .AMULTSEL("AD"), .A_INPUT("DIRECT"), .BMULTSEL("B"), .B_INPUT("DIRECT"),
    .PREADDINSEL("A"), .RND(48'hFFFF_FFFF_FFFF), .USE_MULT("MULTIPLY"),
    .USE_SIMD("ONE48"), .USE_WIDEXOR("FALSE"), .XORSIMD("XOR24_48_96"),
    .AUTORESET_PATDET("NO_RESET"), .AUTORESET_PRIORITY("RESET"),
    .MASK(48'h3FFF_FFFF_FFFF), .PATTERN(48'h0), .SEL_MASK("MASK"),
    .SEL_PATTERN("PATTERN"), .USE_PATTERN_DETECT("NO_PATDET"),
    .ACASCREG(1), .ADREG(1), .ALUMODEREG(0), .AREG(1), .BCASCREG(2), .BREG(2),
    .CARRYINREG(0), .CARRYINSELREG(0), .CREG(0), .DREG(1), .INMODEREG(1),
    .MREG(0), .OPMODEREG(0), .PREG(1)
  ) u_dsp (
    .CLK(clk),
    .A({{3{a[26]}}, a}), .B({{10{b[7]}}, b}), .C(48'd0), .D(d), .CARRYIN(1'b0),
    .ACIN(30'd0), .BCIN(18'd0), .PCIN(pcin), .CARRYCASCIN(1'b0), .MULTSIGNIN(1'b0),
    .INMODE(inmode), .OPMODE(OPM), .ALUMODE(4'b0000), .CARRYINSEL(3'b000),
    .CEA1(1'b1), .CEA2(1'b1), .CEAD(1'b1), .CEALUMODE(1'b0), .CEB1(1'b1), .CEB2(1'b1),
    .CEC(1'b0), .CECARRYIN(1'b0), .CECTRL(1'b0), .CED(1'b1), .CEINMODE(1'b1),
    .CEM(1'b0), .CEP(1'b1),
    .RSTA(rst), .RSTALLCARRYIN(rst), .RSTALUMODE(rst), .RSTB(rst), .RSTC(rst),
    .RSTCTRL(rst), .RSTD(rst), .RSTINMODE(rst), .RSTM(rst), .RSTP(rst),
    .ACOUT(), .BCOUT(), .CARRYCASCOUT(), .MULTSIGNOUT(), .PCOUT(pcout),
    .OVERFLOW(), .PATTERNBDETECT(), .PATTERNDETECT(), .UNDERFLOW(),
    .CARRYOUT(), .P(p), .XOROUT()
  );
endmodule
