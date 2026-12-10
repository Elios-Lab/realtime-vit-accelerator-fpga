// ============================================================================
//  wl_softmax_lane.v -- one integer-only softmax lane (one row of scores,
//  one 8-bit element per clock).
//
//  The softmax runs in three stages: (1) max, (2) sum of exp and log,
//  (3) output. The lane has NO private row buffer: the shared score buffer
//  is fetched three times (one pass per stage), and all 32 lanes run in
//  lockstep on one shared control word.
//
//  ARITHMETIC, with every width sized to its value range:
//    dc   = code - max          in [-255, 0]          9 b signed
//    pz   = dc * cz             cz < 2^CZW-1          9+CZW b   (2 DSP, or
//                                                     a table with SMX_TABLE)
//    z    = (pz >>> 16) - L     |z| < 2^27 required
//    u    = z[27:16]            integer part          12 b signed
//    vf   = z[15:0]             == z - (u<<16) whenever |z| < 2^27
//    expd = (2^16 + vf) >> -u   < 2^17                17 b
//           (SMX_VC_FLOOR: 2^16 + vf/2)
//    S    = sum expd            <= 197*131071 < 2^25  26 b
//    L    = (w<<16)+(S>>w)-2^16 w = msb(S)-16         23 b signed
//    p    = (expd*128 + 2^15) >> 16, clamp 0..128     expd*128 is a shift
//
//  CONTROL (shared by all lanes, registered by the parent):
//    c_v   slot valid          c_ph  0 = MAX, 1 = EXP, 2 = OUT
//    c_kv  element is real (column < m); pad slots never touch max/S and
//          produce prob 0 in OUT
//    c_first / c_last  first / last REAL element of the pass
//  Pass boundaries: max is final 1 cycle after the last MAX element (the
//  next element may be the first EXP one); L is final 8 cycles after the
//  last EXP element enters, so the parent stalls >= 8 cycles before the
//  first OUT element (it uses 12).
// ============================================================================
`include "vit_wl_params.vh"   // the switches (SMX_TABLE) come from this header
module wl_softmax_lane #(
  parameter CZW = 36
)(
  input  wire                  clk,
  input  wire                  c_v,
  input  wire [1:0]            c_ph,
  input  wire                  c_kv,
  input  wire                  c_first,
  input  wire                  c_last,
`ifndef SMX_TABLE
  input  wire signed [CZW-1:0] cz,
`else
  input  wire signed [CZW-1:0] cz,        // unused when the product table is on (kept for the port contract)
  input  wire                  tw_en,     // product-table write (from the parent's fill FSM)
  input  wire [7:0]            tw_addr,   //      index = -dc (0..255)
  input  wire signed [27:0]    tw_data,   //      (dc x cz) >>> 16 for that dc
`endif
  input  wire [7:0]            code,
  output reg                   o_v,
  output reg  [7:0]            o_prob
);
  localparam PH_MAX = 2'd0, PH_EXP = 2'd1, PH_OUT = 2'd2;

  // ---- s1: max (MAX pass) / dc = code - max (EXP, OUT) -------------------
  reg  [7:0]        maxc;
  reg               v1, kv1, f1, l1;
  reg  [1:0]        ph1;
  reg signed [8:0]  dc1;
  always @(posedge clk) begin
    if (c_v && c_kv && c_ph == PH_MAX)
      maxc <= (c_first || code > maxc) ? code : maxc;
    v1  <= c_v && (c_ph != PH_MAX);
    ph1 <= c_ph;  kv1 <= c_kv;  f1 <= c_first;  l1 <= c_last;
    dc1 <= $signed({1'b0, code}) - $signed({1'b0, maxc});
  end

`ifndef SMX_TABLE
  // ---- s2/s3: pz = dc * cz (registered twice: DSP MREG + PREG) -----------
  reg signed [CZW+8:0] m2, p3;
`else
  // ---- s2/s3 with SMX_TABLE: the dc x cz product (2 DSP per lane) is a TABLE:
  //  tab[-dc] = (dc x cz) >>> 16 for dc in [-255, 0], 256 x 28 b LUTRAM per lane, filled by
  //  the parent whenever cz changes (one 45-bit accumulator, P(i) = P(i-1) - cz, no DSP).
  //  Two register stages (table read, then p3z), so the lane latency is the same as with
  //  the DSP product; s4 uses only p3 >>> 16, which is exactly the stored value -> bit-exact.
  (* ram_style = "distributed" *) reg signed [27:0] tab [0:255];   // LUTRAM is forced (synthesis infers block RAM otherwise)
  reg signed [27:0] t2, p3z;
`endif
  reg               v2, kv2, f2, l2, v3, kv3, f3, l3;
  reg  [1:0]        ph2, ph3;
`ifdef SMX_TABLE
  wire [7:0]        t_idx = (-dc1);           // dc1 in [-255, 0] -> 0..255
  always @(posedge clk) if (tw_en) tab[tw_addr] <= tw_data;
`endif
  always @(posedge clk) begin
`ifndef SMX_TABLE
    m2 <= dc1 * cz;
    p3 <= m2;
`else
    t2  <= tab[t_idx];
    p3z <= t2;
`endif
    v2 <= v1;  ph2 <= ph1;  kv2 <= kv1;  f2 <= f1;  l2 <= l1;
    v3 <= v2;  ph3 <= ph2;  kv3 <= kv2;  f3 <= f2;  l3 <= l2;
  end

  // ---- s4: z, exponent split ---------------------------------------------
  reg signed [22:0] L;
`ifndef SMX_TABLE
  wire signed [CZW-8:0] zc = p3 >>> 16;
`else
  wire signed [CZW-8:0] zc = p3z;             // table value == (dc x cz) >>> 16
`endif
  wire signed [CZW-7:0] z  = (ph3 == PH_OUT) ? (zc - L) : zc;
  wire signed [11:0]    u  = z[27:16];
  reg  [16:0]       epre4;
  reg  [11:0]       sh4;
  reg               v4, kv4, f4, l4;
  reg  [1:0]        ph4;
  always @(posedge clk) begin
`ifdef SMX_VC_FLOOR
    epre4 <= 17'd65536 + {2'b00, z[15:1]};        // floor u, 1+0.5v
`else
    //  u = CEIL(log2e*x), 2^v ~ 1+0.5v on (-1,0]  ==  floor u
    //  with (1+v): the chord of 2^v (golden model: SMX28=ceil).
    //  65536 + 65535 < 2^17: expd5 stays 17 b; S <= 197*131071 < 2^25 (26 b).
    epre4 <= 17'd65536 + {1'b0, z[15:0]};
`endif
    sh4   <= -u;                         // unsigned shift amount
    v4 <= v3;  ph4 <= ph3;  kv4 <= kv3;  f4 <= f3;  l4 <= l3;
  end

  // ---- s5: expd = epre >> -u ---------------------------------------------
  reg  [16:0]       expd5;
  reg               v5, kv5, f5, l5;
  reg  [1:0]        ph5;
  always @(posedge clk) begin
    expd5 <= (sh4 >= 12'd17) ? 17'd0 : (epre4 >> sh4);
    v5 <= v4;  ph5 <= ph4;  kv5 <= kv4;  f5 <= f4;  l5 <= l4;
  end

  // ---- EXP: S accumulate; LOG two stages after the last real element ----
  reg  [25:0]       S;
  reg               lg_a, lg_b;
  reg  [4:0]        sbit_b;
  reg  [25:0]       S_b;
  integer sb;
  reg  [4:0]        sbit_c;
  always @(posedge clk) begin
    if (v5 && kv5 && ph5 == PH_EXP)
      S <= f5 ? {9'd0, expd5} : S + {9'd0, expd5};
    lg_a <= v5 && kv5 && l5 && ph5 == PH_EXP;      // S final next cycle
    // LOG stage A: leading one of S (S >= 2^16 for every real row)
    sbit_c = 5'd0;
    for (sb = 0; sb < 26; sb = sb + 1) if (S[sb]) sbit_c = sb[4:0];
    lg_b   <= lg_a;
    if (lg_a) begin sbit_b <= sbit_c; S_b <= S; end
    // LOG stage B: L = (w<<16) + (S>>w) - 2^16, w = sbit-16
    //  (sbit < 16 cannot happen for a real row -- the max element alone
    //  contributes 2^16; the else branch takes S >> w as 0 in that case)
    if (lg_b) begin
      if (sbit_b >= 5'd16)
        L <= $signed({18'd0, sbit_b - 5'd16}) * 23'sd65536
             + $signed({1'b0, S_b >> (sbit_b - 5'd16)}) - 23'sd65536;
      else
        L <= ($signed({18'd0, sbit_b}) - 23'sd16) * 23'sd65536 - 23'sd65536;
    end
  end

  // ---- OUT: probability scale 128:
  //      p128 = (expd*128 + 2^15) >> 16, clamp 0..128 (golden model: SMX_PMAX=128) ----
  reg  [25:0]       pp6;
  reg               v6, kv6;
  wire [25:0]       e6 = {9'd0, expd5};
  always @(posedge clk) begin
    pp6 <= e6 << 7;                                // expd * 128, a shift
    v6  <= v5 && ph5 == PH_OUT;
    kv6 <= kv5;
  end
  wire [25:0] p255 = (pp6 + 26'd32768) >> 16;
  always @(posedge clk) begin
    o_v    <= v6;
    o_prob <= !kv6 ? 8'd0 : (p255 > 26'd128) ? 8'd128 : p255[7:0];   // 0..128
  end
endmodule
