// ============================================================================
//  wl_gelu.v  -  GELU as a pure lookup table (0 DSP; the table holds
//  clip(round(gelu(q*s_in)/s_out)) for q in [-128,127], generated
//  host-side for the deployed scales).
//  LANES parallel lookups per cycle on the requant output row (the upstream
//  wl_requant's sat8 IS the LUT domain clamp). Table is write-loadable at
//  init (one 256-entry image broadcast to all lane copies).
// ============================================================================
`include "vit_wl_params.vh"

module wl_gelu #(
  parameter LANES = 2*`WL_B
)(
  input  wire                  clk,
  input  wire                  rst_n,

  // table load (broadcast to all lane copies)
  input  wire                  lut_we,
  input  wire [7:0]            lut_addr,       // q + 128
  input  wire [7:0]            lut_data,       // int8 gelu output

  // streaming INT8 row
  input  wire                  in_valid,
  input  wire [LANES*8-1:0]    in_row,
  output reg                   out_valid,
  output reg  [LANES*8-1:0]    out_row
);
  genvar g;
  generate
    for (g = 0; g < LANES; g = g + 1) begin : G_LUT
      reg [7:0] lut [0:255];
      always @(posedge clk) begin
        if (lut_we) lut[lut_addr] <= lut_data;
        // lookup: index = int8 + 128 (offset-binary = flip MSB)
        out_row[g*8 +: 8] <= lut[{~in_row[g*8+7], in_row[g*8 +: 7]}];
      end
    end
  endgenerate

  always @(posedge clk) begin
    if (!rst_n) out_valid <= 1'b0;
    else        out_valid <= in_valid;
  end
endmodule
