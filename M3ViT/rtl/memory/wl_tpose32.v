// ============================================================================
//  wl_tpose32.v -- 32 x 32 byte transpose buffer on diagonal (skewed)
//  storage.
//
//  Storage: 32 byte-lane RAMs (LANE k = 32 x 8 bit, distributed), element
//  (row r, col c) lives in lane (r + c) mod 32 at address r. Then
//    * ROW r    = address r in every lane, lane k holds col (k - r) mod 32
//    * COLUMN c = lane k reads address (k - c) mod 32, lane k holds row (k - c) mod 32
//  Each access touches every lane once, so a row OR a column is one cycle:
//  read (async, old tile) and write (sync, new tile) of the same line in the
//  same step (read-before-write).
//  Un-skew: the read bytes are rotated by r (row) or c (column); a 32-byte
//  rotator puts byte for col/row j at position j. The written line is skewed
//  the same way before it enters the lanes.
//
//  Cycle contract: out_v/out_line follow step by one cycle; the orientation
//  alternates per 32-step tile (mode), line i of the old tile is returned
//  while line i of the new tile is written.
// ============================================================================
module wl_tpose32 (   // diagonal-storage transpose buffer
  input  wire         clk,
  input  wire         rst_n,
  input  wire         step,
  input  wire [255:0] in_line,
  output reg          out_v,
  output reg  [255:0] out_line
);
  reg [4:0] i;
  reg       mode;
  // ---- skew the incoming line: byte j of the line goes to lane (j + i) mod 32
  //      (row write: r = i, col j -> lane j+i ; column write: c = i, row j -> lane j+i)
  wire [255:0] in_skew;
  // ---- per-lane address: row access -> i for every lane; column access -> (k - i) mod 32
  wire [4:0]   addr [0:31];
  wire [255:0] rd_skew;                 // lane k -> byte k (still skewed)
  wire [255:0] rd_line;                 // un-skewed: byte j = element j of the line
  genvar k;
  generate for (k = 0; k < 32; k = k + 1) begin : G_LANE
    // rotate-left by i: lane k receives input byte (k - i) mod 32
    wire [4:0] src = k - i;             // mod 32 by width
    assign in_skew[k*8 +: 8] = in_line[src*8 +: 8];
    assign addr[k] = mode ? (k - i) : i; // mod 32 by width
    (* ram_style = "distributed" *) reg [7:0] lane [0:31];
    assign rd_skew[k*8 +: 8] = lane[addr[k]];
    always @(posedge clk) if (step) lane[addr[k]] <= in_skew[k*8 +: 8];
    // un-skew: output byte j comes from lane (j + i) mod 32
    wire [4:0] lsrc = k + i;
    assign rd_line[k*8 +: 8] = rd_skew[lsrc*8 +: 8];
  end endgenerate
  always @(posedge clk) begin
    if (!rst_n) begin
      i <= 5'd0; mode <= 1'b0; out_v <= 1'b0;
    end else begin
      out_v <= step;
      if (step) begin
        out_line <= rd_line;
        i <= i + 5'd1;
        if (i == 5'd31) mode <= ~mode;
      end
    end
  end
endmodule
