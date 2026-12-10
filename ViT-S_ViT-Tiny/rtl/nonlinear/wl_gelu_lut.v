// ============================================================================
//  wl_gelu_lut.v -- the GELU lookup table in block RAM (0 DSP).
//
//  One 256 x 8 table per TWO lanes: a true-dual-port RAMB18 serves both
//  lanes' lookups in the same cycle (port A also takes the table load,
//  which only happens between layers, never during a lookup). 64 lanes ->
//  32 RAMB18 = 16 RAMB36, the count of the reference design (Table III).
//  Index {~msb, low7} and 1-cycle read latency, as in wl_gelu.
// ============================================================================
module wl_gelu_lut (
  input  wire       clk,
  input  wire       we,          // table load (between layers)
  input  wire [7:0] waddr,
  input  wire [7:0] wdata,
  input  wire [7:0] code_a,      // lane 2k
  input  wire [7:0] code_b,      // lane 2k+1
  output reg  [7:0] q_a,
  output reg  [7:0] q_b
);
  (* ram_style = "block" *) reg [7:0] lut [0:255];
  wire [7:0] ia = {~code_a[7], code_a[6:0]};
  wire [7:0] ib = {~code_b[7], code_b[6:0]};
  // port A: load or lookup on ONE address (load wins; never concurrent in use)
  wire [7:0] addr_a = we ? waddr : ia;
  always @(posedge clk) begin
    if (we) lut[addr_a] <= wdata;
    q_a <= lut[addr_a];
  end
  // port B: lookup only
  always @(posedge clk) q_b <= lut[ib];
endmodule
