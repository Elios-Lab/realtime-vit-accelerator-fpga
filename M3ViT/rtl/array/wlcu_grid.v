// ============================================================================
//  wlcu_grid.v -- C parallel WLCU columns (reference design, Sec. III-A /
//  VI-A).
//  Block-level broadcasting: ONE FM slice stream feeds all C columns, each
//  loaded with the weights of a DIFFERENT output block -> C output blocks
//  (C * 2*BP channels) computed simultaneously; FM DRAM traffic / C.
//  Deployed geometry: C=2 columns x R=4 WLCUs x 16x16 PEs = 2048 DSPs.
//  The output-block loop (stepping n0 by C*2*BP) and pass sequencing live in
//  the caller (wl_ctrl inside wl_proj_engine).
// ============================================================================
`include "vit_wl_params.vh"

module wlcu_grid #(
  parameter BP      = `WL_B,
  parameter R       = `WL_R,
  parameter C       = `WL_C,
  parameter FM_W    = `FM_W,
  parameter A_W     = `A_W,
  parameter PMACV_W = `PMACV_W,
  parameter LOOP    = 0,               // 1 = weight-loop column (wlcu_column), the only column type
  //  WL_WCHAIN (vit_wl_params.vh) -> pipelined weight chain instead of the 1-to-(C*R) broadcast.
  //  Topology (matches vivado/xdc/pblock_rows.xdc: column C-1 starts next to the row-Y0 weight front-end):
  //    source -> col C-1: stage R-1 -> ... -> 0 ; col c < C-1 is fed from col c+1's tap after
  //    stage R-2 (c1 s2 at Y2 -> c0 s3 at Y3). Max depth at C=2, R=4: 6 hops = writes land <= 6
  //    cycles later; the wl_ctrl preload schedule has >= 96 cycles of margin at both edges.
`ifdef WL_WCHAIN
  parameter WCH     = 1
`else
  parameter WCH     = 0
`endif
)(
  input  wire                        clk,
  input  wire                        rst_n,

  // ---- weight load: column c, WLCU r strobe = w_we_vec[c*R+r] ----
  input  wire [C*R-1:0]              w_we_vec,
  input  wire                        w_bank,
  input  wire [$clog2(BP)-1:0]       w_row,
  input  wire [BP*A_W-1:0]           w_a_row_flat,
  input  wire [BP-1:0]               w_sf_row_flat,

  // ---- per-column external bias (first pass) ----
  input  wire [C*BP*PMACV_W-1:0]     ext_bias1_flat,
  input  wire [C*BP*PMACV_W-1:0]     ext_bias2_flat,

  // ---- shared FM stream (block-level broadcast) ----
  input  wire                        fm_valid,
  input  wire [R*BP*FM_W-1:0]        fm_slice_flat,
  input  wire                        pass_first,
  input  wire                        pass_last,
  input  wire                        fm_bank,

  // ---- per-column outputs: 2*BP channels each ----
  output wire [C-1:0]                out_valid,
  output wire [C*BP*PMACV_W-1:0]     out1_flat,
  output wire [C*BP*PMACV_W-1:0]     out2_flat
);
  localparam WCHW = C*R + 1 + $clog2(BP) + BP*A_W + BP;
  wire [WCHW-1:0] wch_src = {w_we_vec, w_bank, w_row, w_sf_row_flat, w_a_row_flat};
  wire [WCHW-1:0] col_tap [0:C-1];
  genvar c;
  generate
    for (c = 0; c < C; c = c + 1) begin : G_COL
      if (LOOP) begin : WL
        wire [WCHW-1:0] col_in = (c == C-1) ? wch_src : col_tap[(c == C-1) ? c : c+1];
        wlcu_column #(.BP(BP), .R(R), .FM_W(FM_W), .A_W(A_W), .PMACV_W(PMACV_W),
                         .WCH(WCH), .NWE(C*R), .CIDX(c), .WCHW(WCHW)) u_col (
          .clk(clk), .rst_n(rst_n),
          .w_we_vec(w_we_vec[c*R +: R]), .w_bank(w_bank), .w_row(w_row),
          .w_a_row_flat(w_a_row_flat), .w_sf_row_flat(w_sf_row_flat),
          .wch_in(col_in), .wch_tap(col_tap[c]),
          .ext_bias1_flat(ext_bias1_flat[c*BP*PMACV_W +: BP*PMACV_W]),
          .ext_bias2_flat(ext_bias2_flat[c*BP*PMACV_W +: BP*PMACV_W]),
          .fm_valid(fm_valid), .fm_slice_flat(fm_slice_flat),
          .pass_first(pass_first), .pass_last(pass_last), .fm_bank(fm_bank),
          .out_valid(out_valid[c]),
          .out1_flat(out1_flat[c*BP*PMACV_W +: BP*PMACV_W]),
          .out2_flat(out2_flat[c*BP*PMACV_W +: BP*PMACV_W])
        );
      end
    end
  endgenerate
endmodule
