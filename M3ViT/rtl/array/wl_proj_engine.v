// ============================================================================
//  wl_proj_engine.v -- projection (GEMM) engine: wl_ctrl (zero-bubble
//  schedule) + wlcu_grid (C columns x R WLCUs x BPxBP DI8MAC PEs) +
//  per-column wl_requant. One start pulse computes a full
//  Z[M][N] = X[M][K] x W[K][N] with per-output-channel requant to UINT8
//  codes (see wl_requant.v):
//      code = clamp( ((acc + bias)*m0 + (1<<(14+sh))) >>> (15+sh) + zp, 0,255 )
//  (grid ext-bias is tied to ZERO: the bias is added in the requant, in the
//  accumulator domain.)
//
//  Requant parameters are preloaded into an internal RAM, one entry per
//  (block-set, column): the 2*BP-channel slice used while that block emits.
//  Output: per-column UINT8 row stream with (block, row) indices -- the layer
//  sequencer routes them into the destination FM buffer.
// ============================================================================
`include "vit_wl_params.vh"

module wl_proj_engine #(
  parameter BP      = `WL_B,
  parameter R       = `WL_R,
  parameter C       = `WL_C,
  parameter A_W     = `A_W,
  parameter PMACV_W = `PMACV_W,
  parameter FM_W    = `FM_W,
  parameter MT      = 2*BP*R,
  parameter GAP     = 2,
  parameter CW      = 6,
  parameter MAXBLK  = 32,                // max block-sets (DFF/64/C at BP=16)
  parameter FM_LAT  = 1,                 // FM read latency (see wl_ctrl)
  //  LOOP = 1 (default): the weight-loop array (wlcu / wlcu_column), the
  //  only array wlcu_grid builds. The weight stream carries anti-diagonal
  //  words (see wlcu.v). -d WL_NO_LOOP sets LOOP = 0, which has no array in
  //  this repository.
`ifdef WL_NO_LOOP
  parameter LOOP    = 0
`else
  parameter LOOP    = 1
`endif
)(
  input  wire                     clk,
  input  wire                     rst_n,

  // ---- run configuration ----
  input  wire                     start,
  input  wire [CW-1:0]            npass,
  input  wire [CW-1:0]            nblocks,
  input  wire [$clog2(MT):0]      m_rows,   // live rows/pass (see wl_ctrl);
                                            // tie to MT for fixed chunks
  output wire                     busy,
  output wire                     done,

  // ---- requant param preload: one (block,column) slice per write ----
  //  slice layout: ch-major 2*BP x {M0[15:0], sh[5:0], bias[31:0]}
  input  wire                     prm_we,
  input  wire [$clog2(MAXBLK*C)-1:0] prm_addr,      // block*C + column
  input  wire [2*BP*16-1:0]       prm_m0,
  input  wire [2*BP*6-1:0]        prm_sh,
  input  wire [2*BP*32-1:0]       prm_bias,
  input  wire signed [15:0]       zp_out,        // per-tensor output zp (per pass)
  input  wire                     rq_wrap,       // requant mod-2^PMACV_W unwrap (FC2)
  //  rq_ovr (the "Aligner & Quantizer" of the reference design): QK-transpose
  //  scores leave the array through THIS quantizer with per-tensor constants
  //  -- every lane and block uses {m0, sh} = {ovr_m0, ovr_sh}, bias 0.
  //  wl_requant's ((acc*m0) >>> (14+sh) + 1) >>> 1 equals
  //  (acc*m0 + 2^(14+sh)) >>> (15+sh) over its shift range.
  input  wire                     rq_ovr,
  input  wire signed [15:0]       ovr_m0,
  input  wire [5:0]               ovr_sh,

  // ---- FM buffer read (FM_LAT-cycle latency, external) ----
  output wire                     fm_req,
  output wire [$clog2(MT)-1:0]    fm_row,
  output wire [CW-1:0]            fm_kblk,
  input  wire [R*BP*FM_W-1:0]     fm_slice,

  // ---- weight stream (schedule order; wl_ctrl contract) ----
  input  wire                     ws_valid,
  output wire                     ws_pop,
  input  wire [BP*A_W-1:0]        ws_a_row,
  input  wire [BP-1:0]            ws_sf_row,

  // ---- UINT8 output row stream, per column ----
  output wire [C-1:0]             o_valid,
  output wire [C*2*BP*8-1:0]      o_row,          // 2*BP uint8 codes per column
  output wire [C*CW-1:0]          o_block,        // block-set of each column's row
  output wire [C*$clog2(MT)-1:0]  o_mrow,         // row index within the block
  // ---- RAW PMACV taps (pre-requant): scores for the softmax path ----
  output wire [C-1:0]             raw_valid,
  output wire [C*BP*PMACV_W-1:0]  raw_out1,
  output wire [C*BP*PMACV_W-1:0]  raw_out2
);
  // ------------------------------------------------------------------
  // controller + grid
  // ------------------------------------------------------------------
  wire [C*R-1:0]           w_we_vec;
  wire                     w_bank;
  wire [$clog2(BP)-1:0]    w_row_i;
  wire [BP*A_W-1:0]        w_a_row_flat;
  wire [BP-1:0]            w_sf_row_flat;
  wire                     fm_valid, pass_first, pass_last, fm_bank;
  wire [CW-1:0]            cur_block;
  wire [C-1:0]             g_ovld;
  wire [C*BP*PMACV_W-1:0]  g_out1, g_out2;

  wl_ctrl #(.BP(BP), .R(R), .C(C), .A_W(A_W), .MT(MT), .GAP(GAP), .CW(CW),
            .FM_LAT(FM_LAT), .LOOP(LOOP)) u_ctrl (
    .clk(clk), .rst_n(rst_n),
    .start(start), .npass(npass), .nblocks(nblocks), .m_rows(m_rows),
    .busy(busy), .done(done),
    .fm_req(fm_req), .fm_row(fm_row), .fm_kblk(fm_kblk),
    .ws_valid(ws_valid), .ws_pop(ws_pop),
    .ws_a_row(ws_a_row), .ws_sf_row(ws_sf_row),
    .cur_block(cur_block), .out_block(),
    .w_we_vec(w_we_vec), .w_bank(w_bank), .w_row(w_row_i),
    .w_a_row_flat(w_a_row_flat), .w_sf_row_flat(w_sf_row_flat),
    .fm_valid(fm_valid), .pass_first(pass_first), .pass_last(pass_last),
    .fm_bank(fm_bank)
  );

  wlcu_grid #(.BP(BP), .R(R), .C(C), .FM_W(FM_W), .A_W(A_W), .PMACV_W(PMACV_W),
              .LOOP(LOOP)) u_grid (
    .clk(clk), .rst_n(rst_n),
    .w_we_vec(w_we_vec), .w_bank(w_bank), .w_row(w_row_i),
    .w_a_row_flat(w_a_row_flat), .w_sf_row_flat(w_sf_row_flat),
    .ext_bias1_flat({C*BP*PMACV_W{1'b0}}),      // bias lives in the requant
    .ext_bias2_flat({C*BP*PMACV_W{1'b0}}),
    .fm_valid(fm_valid), .fm_slice_flat(fm_slice),
    .pass_first(pass_first), .pass_last(pass_last), .fm_bank(fm_bank),
    .out_valid(g_ovld), .out1_flat(g_out1), .out2_flat(g_out2)
  );

  assign raw_valid = g_ovld;
  assign raw_out1  = g_out1;
  assign raw_out2  = g_out2;

  // ------------------------------------------------------------------
  // requant param RAM + per-column output counters/requant
  // ------------------------------------------------------------------
  //  the param store lives as per-lane banks INSIDE each G_RQ column (see
  //  there), 54 bits wide each, instead of one flat 512/192/1024-bit-wide
  //  array. Every bank writes the same address on prm_we, so no write
  //  serialisation is needed.

  genvar c;
  generate
    for (c = 0; c < C; c = c + 1) begin : G_RQ
      // output ordering is strict: rows 0..m_rows-1 of block 0, then
      // block 1, ... (m_rows = MT in fixed-chunk mode)
      reg [$clog2(MT)-1:0]     cnt_row;
      reg [CW-1:0]             cnt_blk;
      always @(posedge clk) begin
        if (!rst_n || start) begin
          cnt_row <= 0; cnt_blk <= 0;
        end else if (g_ovld[c]) begin
          if (cnt_row == m_rows - 1) begin
            cnt_row <= 0;
            cnt_blk <= cnt_blk + 1'b1;
          end else cnt_row <= cnt_row + 1'b1;
        end
      end

      //  SYNC param fetch. The read address LEADS by one cycle -- prm_idx_nx
      //  is the value cnt_blk*C+c will have NEXT cycle -- so the registered
      //  (BRAM) read lands its params exactly when the requant's input stage
      //  consumes them, including the first row after a block switch.
      wire [CW-1:0] cnt_blk_nx =
        (g_ovld[c] && cnt_row == m_rows - 1) ? cnt_blk + 1'b1 : cnt_blk;
      wire [$clog2(MAXBLK*C)-1:0] prm_idx_nx = cnt_blk_nx * C + c;
      //  32 per-lane banks x MAXBLK*C x 54b {bias, sh, m0}; each column has
      //  its own copy (the two columns read different prm_idx), both written
      //  in parallel on prm_we
      wire [2*BP*16-1:0] m0_q;
      wire [2*BP*6-1:0]  sh_q;
      wire [2*BP*32-1:0] bs_q;
      genvar gl;
      for (gl = 0; gl < 2*BP; gl = gl + 1) begin : G_PRM
        //  per-lane table of the per-block requant constants (54 b x
        //  MAXBLK*C), loaded between GEMMs and read at low rate. Block RAM;
        //  the read is registered.
        (* ram_style = "block" *) reg [53:0] mem [0:MAXBLK*C-1];
        reg [53:0] q;
        always @(posedge clk) begin
          if (prm_we) mem[prm_addr] <= {prm_bias[gl*32 +: 32],
                                        prm_sh[gl*6 +: 6],
                                        prm_m0[gl*16 +: 16]};
          q <= mem[prm_idx_nx];
        end
        assign m0_q[gl*16 +: 16] = rq_ovr ? ovr_m0 : q[15:0];
        assign sh_q[gl*6  +: 6]  = rq_ovr ? ovr_sh : q[21:16];
        assign bs_q[gl*32 +: 32] = rq_ovr ? 32'd0  : q[53:22];
      end

      wl_requant #(.BP(BP), .PMACV_W(PMACV_W)) u_rq (
        .clk(clk), .rst_n(rst_n),
        .in_valid(g_ovld[c]),
        .in1_flat(g_out1[c*BP*PMACV_W +: BP*PMACV_W]),
        .in2_flat(g_out2[c*BP*PMACV_W +: BP*PMACV_W]),
        .m0_flat  (m0_q),
        .sh_flat  (sh_q),
        .bias_flat(bs_q),
        .wrap_md(rq_wrap),
        .zp_out(zp_out),
        .out_valid(o_valid[c]),
        .out_row  (o_row[c*2*BP*8 +: 2*BP*8])
      );

      // index outputs aligned with wl_requant's 5-cycle latency
      reg [CW-1:0]          blk_d1, blk_d2, blk_d3, blk_d4, blk_d5;
      reg [$clog2(MT)-1:0]  row_d1, row_d2, row_d3, row_d4, row_d5;
      always @(posedge clk) begin
        blk_d1 <= cnt_blk;  row_d1 <= cnt_row;
        blk_d2 <= blk_d1;   row_d2 <= row_d1;
        blk_d3 <= blk_d2;   row_d3 <= row_d2;
        blk_d4 <= blk_d3;   row_d4 <= row_d3;
        blk_d5 <= blk_d4;   row_d5 <= row_d4;
      end
      assign o_block[c*CW +: CW]                 = blk_d5;
      assign o_mrow [c*$clog2(MT) +: $clog2(MT)] = row_d5;
    end
  endgenerate
endmodule
