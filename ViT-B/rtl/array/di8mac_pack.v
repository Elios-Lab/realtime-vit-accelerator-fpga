// ============================================================================
//  di8mac_pack.v -- online DI8MAC operand packer.
//
//  Packs a row of BP weight pairs (2*BP int8 values) into the DI8MAC packed
//  operand + subtract-flag format in hardware, one row per cycle. The
//  runtime K/V/probability tensors are packed on chip this way, without a
//  DRAM round trip through the PS.
//
//  Encode per pair (w1 -> A1 field, w2 -> A2 field):
//    w2 >= 0 :  SF=0, A1 =  w1, A2 =  w2
//    w2 <  0 :  SF=1, A1 = -w1, A2 = -w2
//  A1 is a 9-bit signed field (A_W=26 convention: covers +128 when w1=-128);
//  A2 is unsigned [0,128]. Purely combinational per pair + one output
//  register: 1-cycle latency, BP pairs/cycle -- matches the weight-stream
//  contract of wl_ctrl (ws_a_row/ws_sf_row) directly.
// ============================================================================
`include "vit_wl_params.vh"

module di8mac_pack #(
  parameter BP  = `WL_B,
  parameter A_W = `A_W
)(
  input  wire                   clk,
  input  wire                   rst_n,
  input  wire                   in_valid,
  input  wire [BP*16-1:0]       w_pairs,     // pair i: {w2_i8, w1_i8}
  output reg                    out_valid,
  output reg  [BP*A_W-1:0]      a_row,
  output reg  [BP-1:0]          sf_row
);
  integer i;
  reg signed [7:0]  w1, w2;
  reg signed [8:0]  a1;                      // 9-bit: holds +128
  reg        [8:0]  a2;                      // unsigned [0,128]
  reg               sf;

  always @(posedge clk) begin
    if (!rst_n) begin
      out_valid <= 1'b0;
    end else begin
      out_valid <= in_valid;
      for (i = 0; i < BP; i = i + 1) begin
        w1 = $signed(w_pairs[i*16    +: 8]);
        w2 = $signed(w_pairs[i*16 + 8 +: 8]);
        if (w2 >= 0) begin
          sf = 1'b0; a1 = w1;  a2 = {1'b0, w2[7:0]};
        end else begin
          sf = 1'b1; a1 = -w1; a2 = -{w2[7], w2};   // |w2| <= 128 fits 9b
        end
        a_row [i*A_W +: A_W] <= {a1, 17'b0} | {17'b0, a2};
        sf_row[i]            <= sf;
      end
    end
  end
endmodule
