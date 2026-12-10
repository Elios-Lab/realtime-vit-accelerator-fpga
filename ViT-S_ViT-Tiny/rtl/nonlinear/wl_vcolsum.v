// ============================================================================
//  wl_vcolsum.v -- runtime V column-sum unit. It lets the u8 probabilities
//  pass through the int8 FM port at FULL PRECISION:
//
//    SV truth:  acc(r,c) = sum_k p(r,k) * Vhat(k,c)
//    engine  :  probs stored as RAW u8 p; the global FM recenter yields
//               phat = p - 128  ->  acc_mac = sum_k phat * Vhat
//    residue :  acc = acc_mac + 128 * colsum(c),  colsum(c) = sum_k Vhat(k,c)
//
//  Vhat is RUNTIME data (per image) -> the SV prm bias is computed on
//  the fly: this unit taps the V-capture stream of wl_accel_core
//  (cap_valid & cap_sel_v; cap_data already MSB-flipped = Vhat int8), keeps
//  DA per-channel sums (197 tokens * |128| <= 25,216 -> 16-bit signed), and
//  serves  bias(c) = colsum(c) << 7  on a sync read port for the SV-pass
//  prm mux in wl_accel_core.
//
//  clr: pulse at the start of each layer's V capture (Wv e_start) -- sums
//  accumulate across all capture beats of the layer, all heads at once
//  (channel-parallel), and stay stable through the whole attention phase.
// ============================================================================
`include "vit_wl_params.vh"

module wl_vcolsum #(
  parameter DA    = `VIT_D_ATTN,       // 768 (12 heads x 64)
  parameter LANES = 32                 // capture row width (2*BP)
)(
  input  wire                   clk,
  input  wire                   rst_n,
  input  wire                   clr,          // start of a layer's V capture
  // V capture tap (post MSB-flip: int8 Vhat lanes)
  input  wire                   cap_valid,
  input  wire                   cap_sel_v,
  input  wire [5:0]             cap_chgrp,    // which 32-channel group
  input  wire [LANES*8-1:0]     cap_data,     // Vhat int8 x LANES
  // sync bias read: SV prm mux addresses a 32-channel group; data lands
  // one cycle later (same contract as the system prm providers)
  input  wire [5:0]             rd_chgrp,
  output wire signed [LANES*24-1:0] bias_row  // 128*colsum per lane (24b)
);
  localparam integer NG = DA / LANES;          // 24 channel groups

  //  STORAGE: 32 per-lane distributed-RAM banks (32 x 16b each), NOT one
  //  `reg [15:0] sums [0:767]` array. A flat array infers 12,288 FFs
  //  with a VARIABLE-indexed write (32 lanes scattered into any of 24
  //  groups => 768 x 16 hold/load muxes) and a 24:1 read mux per lane per
  //  bit, with long wires across the die. Per-lane LUTRAM makes both
  //  ports local: read = 1 LUT level, accumulate = 1 LUT + one 16b carry.
  //  Cost ~512 LUT as memory.
  //
  //  CLEAR is O(1) via a per-GROUP validity flag (NG bits), not a walk
  //  and not a 12,288-FF broadcast reset: a group's first capture beat
  //  of a pass writes its lane value DIRECTLY (stored value treated as
  //  zero) and sets the flag; later beats accumulate. clr just drops the
  //  NG flags. No cycles are stolen, so no capture beat is lost and clr
  //  stays a single-cycle pulse.
  reg [31:0] grp_vld;
  wire       acc_en = cap_valid & cap_sel_v;
  wire [4:0] wr_adr = cap_chgrp[4:0];
  wire       first  = ~grp_vld[wr_adr];
  always @(posedge clk) begin
    if (!rst_n || clr) grp_vld <= 32'd0;
    else if (acc_en)   grp_vld[wr_adr] <= 1'b1;
  end

  genvar g;
  generate
    for (g = 0; g < LANES; g = g + 1) begin : G_LANE
      (* ram_style = "distributed" *) reg signed [15:0] mem [0:31];
      wire signed [15:0] cur  = first ? 16'sd0 : mem[wr_adr];
      wire signed [15:0] nxt  = cur + {{8{cap_data[g*8 + 7]}},
                                       cap_data[g*8 +: 8]};
      always @(posedge clk) if (acc_en) mem[wr_adr] <= nxt;

      //  sync read: bias = colsum << 7 (x128); an un-captured group reads
      //  as zero. Widen BEFORE the shift -- the shift left-operand is
      //  context-sized and a 16-bit temp would truncate.
      wire signed [15:0] rdv = grp_vld[rd_chgrp[4:0]] ? mem[rd_chgrp[4:0]]
                                                      : 16'sd0;
      wire signed [23:0] rdx = {{8{rdv[15]}}, rdv};
      reg  signed [23:0] bq;
      always @(posedge clk) bq <= rdx <<< 7;
      assign bias_row[g*24 +: 24] = bq;
    end
  endgenerate
endmodule
