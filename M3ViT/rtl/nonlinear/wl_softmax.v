// ============================================================================
//  wl_softmax.v -- softmax unit: 8-bit score buffer for one head, 32 softmax
//  lanes and the probability write into the FM buffer.
//
//    collect   QK-transpose rows arrive ALREADY 8-bit: the engine's own
//              output quantizer (the reference design's "Aligner &
//              Quantizer") requantizes them with the per-tensor score
//              constants (wl_proj_engine rq_ovr). One head is stored:
//              2 banks (32-column group parity) x MTOK x 4 slots x 256 b,
//              addressed {bank, row*slots + slot}.
//    fetch     per 32-row group g, three passes (MAX, EXP+LOG, OUT), each
//              pass reading the group's NT 32x32 tiles (NT = 2*ceil(m/64):
//              the even round-up makes the last pass write the all-zero
//              buddy word SV fetches as padding).
//    reshape   wl_tpose32, an 8-kb temporary buffer: row words in, one
//              column of 32 rows out per clock.
//    engines   32 x wl_softmax_lane, each one row, one 8-bit element per clock.
//              The dc * cz product is 2 DSP per lane, or a table per lane
//              when SMX_TABLE is defined.
//    write     a second wl_tpose32 turns the OUT columns back into 32-byte
//              row words, written one per clock into the FM buffer
//              (wl_fmbuf, pw_* port) at row*FH + cg/2, bank cg%2 -- the
//              layout SV reads.
//
//  SCHEDULE (reference design, Fig. 11): the sequencer runs QKt(h) ->
//  softmax(h) -> SV(h) -> QKt(h+1); smx_go comes after QKt(h)'s drain, so
//  every score is written before the first fetch. smx_ready counts finished
//  heads (the SV gate), smx_clear restarts the count each layer.
// ============================================================================
`include "vit_wl_params.vh"   // the switches (SMX_TABLE) come from this header
module wl_softmax #(
  parameter MTOK = 197,
  parameter FH   = 48,          // FM-buffer slot stride per row (DFF/64)
  parameter CZW  = 36
)(
  input  wire               clk,
  input  wire               rst_n,
  input  wire [8:0]         m_cur,
  input  wire signed [63:0] cz_in,

  // ---- collect: engine requant output, two-bank shape (ov2/orow2/...) ----
  input  wire               collect_en,
  input  wire [1:0]         ov2,
  input  wire [511:0]       orow2,
  input  wire [11:0]        oblk2,
  input  wire [15:0]        omr2,
  input  wire [7:0]         row_base,

  // ---- control ----
  input  wire               smx_go,
  input  wire               smx_clear,
  output reg                smx_busy,
  output reg  [4:0]         smx_ready,

  // ---- probability writes into the FM buffer ----
  output reg                pw_en,
  output reg                pw_bank,
  output reg  [19:0]        pw_addr,
  output reg  [255:0]       pw_data
);
  localparam integer SLOTS = (MTOK + 63) / 64;            // 4
  localparam integer DEP   = MTOK * SLOTS;                // 788 per bank
  localparam [1:0]   PH_MAX = 2'd0, PH_EXP = 2'd1, PH_OUT = 2'd2;
  localparam integer STALL_OUT = 12;                      // L barrier

  // =================== score buffer: one head, 8-bit ====================
  (* ram_style = "block" *) reg [255:0] sm0 [0:DEP-1];
  (* ram_style = "block" *) reg [255:0] sm1 [0:DEP-1];
  reg          sw_en0, sw_en1;
  reg [9:0]    sw_a0, sw_a1;
  reg [255:0]  sw_d0, sw_d1;
  wire [8:0]   cw_row0 = row_base + omr2[7:0];
  wire [8:0]   cw_row1 = row_base + omr2[15:8];
  always @(posedge clk) begin
    sw_en0 <= collect_en && ov2[0] && (cw_row0 < m_cur);
    sw_en1 <= collect_en && ov2[1] && (cw_row1 < m_cur);
    sw_a0  <= cw_row0 * SLOTS + oblk2[5:0];
    sw_a1  <= cw_row1 * SLOTS + oblk2[11:6];
    sw_d0  <= orow2[255:0];
    sw_d1  <= orow2[511:256];
  end

  // =================== fetch sequencer ==================================
  reg  [8:0]   m_q;
  reg  [3:0]   ng;                    // row groups  ceil(m/32)
  reg  [3:0]   nt;                    // tiles/pass  2*ceil(m/64)
  reg  signed [CZW-1:0] cz_q;
  reg          run, dmy;
  reg  [3:0]   g, cg;
  reg  [1:0]   ph;
  reg  [4:0]   i;
  reg  [4:0]   stall;
`ifdef SMX_TABLE
  //  product-table fill
  reg          fill_run, fill_ok;
  reg  [7:0]   fill_i;
  reg  signed [44:0] fill_acc;
  reg  [CZW-1:0] fill_cz, cz_fill;
  reg          tw_en;  reg [7:0] tw_addr;  reg signed [27:0] tw_data;
`endif
  // issue-stage registers (cycle a)
  reg          is_v, is_dmy, is_rd, is_bank;
  reg  [9:0]   is_addr;
  reg  [1:0]   is_ph;
  reg  [3:0]   is_g, is_cg;
  wire [8:0]   f_row = {g, 5'd0} + i;
  wire         f_last_tile = (cg + 4'd1 == nt);

  always @(posedge clk) begin
    if (!rst_n) begin
      run <= 1'b0; dmy <= 1'b0; is_v <= 1'b0; stall <= 0;
      g <= 0; cg <= 0; ph <= 0; i <= 0;
`ifdef SMX_TABLE
      fill_run <= 1'b0; fill_ok <= 1'b0; fill_i <= 0; fill_acc <= 0; fill_cz <= 0; cz_fill <= 0;
      tw_en <= 1'b0; tw_addr <= 0; tw_data <= 0;
`endif
    end else begin
      is_v <= 1'b0;
`ifdef SMX_TABLE
      tw_en <= 1'b0;
`endif
      if (smx_go) begin
        m_q  <= m_cur;
        ng   <= (m_cur + 9'd31) >> 5;
        nt   <= ((m_cur + 9'd63) >> 6) << 1;
        cz_q <= cz_in[CZW-1:0];
`ifndef SMX_TABLE
        run  <= 1'b1; dmy <= 1'b0;
`else
        //  (Re)fill the lanes' product tables first when cz changed (layer switch):
        //  256 cycles, P(i) = -i * cz by repeated subtraction, zc = P >>> 16. The fetch
        //  starts when the fill ends (run is raised by the fill FSM), so the first tile
        //  always reads a complete table. ~3k cycles per inference, no DSP.
        if (cz_in[CZW-1:0] != cz_fill || !fill_ok) begin
          fill_run <= 1'b1; fill_i <= 8'd0; fill_acc <= 45'sd0; fill_cz <= cz_in[CZW-1:0];
        end else run <= 1'b1;
        dmy <= 1'b0;
`endif
        g <= 0; cg <= 0; ph <= PH_MAX; i <= 0; stall <= 0;
`ifdef SMX_TABLE
      end else if (fill_run) begin
        tw_en   <= 1'b1;
        tw_addr <= fill_i;
        tw_data <= fill_acc[44:16];                   // (-i * cz) >>> 16, 28 b (|.| < 2^27)
        fill_acc <= fill_acc - {{9{1'b0}}, fill_cz};  // next: -(i+1) * cz
        fill_i  <= fill_i + 8'd1;
        if (fill_i == 8'd255) begin fill_run <= 1'b0; fill_ok <= 1'b1; cz_fill <= fill_cz; run <= 1'b1; end
`endif
      end else if (run) begin
        if (stall != 0) stall <= stall - 5'd1;
        else begin
          is_v    <= 1'b1;
          is_dmy  <= dmy;
          is_ph   <= ph;  is_g <= g;  is_cg <= cg;
          is_rd   <= !dmy && (f_row < m_q) && ({cg, 5'd0} < m_q);
          is_bank <= cg[0];
          is_addr <= f_row * SLOTS + cg[3:1];
          i <= i + 5'd1;
          if (i == 5'd31) begin
            if (dmy) begin
              run <= 1'b0;                          // last tile flushed in
            end else if (!f_last_tile) begin
              cg <= cg + 4'd1;
              //  L barrier: OUT tile 0 drains while OUT tile 1 fills, so
              //  pausing before tile 1 gives the lanes' LOG time to finish
              if (ph == PH_OUT && cg == 4'd0) stall <= STALL_OUT;
            end else begin
              cg <= 4'd0;
              if (ph != PH_OUT) ph <= ph + 2'd1;
              else begin
                ph <= PH_MAX;
                if (g + 4'd1 == ng) dmy <= 1'b1;    // one dummy tile flushes
                else g <= g + 4'd1;
              end
            end
          end
        end
      end
    end
  end
  //  stall before OUT tile 1 is set when tile 0's last line issues, so the
  //  pause lands exactly between the two fills

  // ---- score read: BRAM (a+1) + output register (a+2) ----
  reg  [255:0] rq0, rq1, rd_w;
  reg          r1_v, r1_rd, r1_bank, r1_dmy;
  reg  [1:0]   r1_ph;  reg [3:0] r1_g, r1_cg;
  reg          r2_v, r2_dmy;
  reg  [1:0]   r2_ph;  reg [3:0] r2_g, r2_cg;
  always @(posedge clk) begin
    if (is_v && is_rd && !is_bank) rq0 <= sm0[is_addr];
    if (is_v && is_rd &&  is_bank) rq1 <= sm1[is_addr];
    if (sw_en0) sm0[sw_a0] <= sw_d0;
    if (sw_en1) sm1[sw_a1] <= sw_d1;
  end
  always @(posedge clk) begin
    if (!rst_n) begin r1_v <= 1'b0; r2_v <= 1'b0; end
    else begin
      r1_v <= is_v;  r1_rd <= is_rd;  r1_bank <= is_bank;  r1_dmy <= is_dmy;
      r1_ph <= is_ph;  r1_g <= is_g;  r1_cg <= is_cg;
      r2_v <= r1_v;  r2_dmy <= r1_dmy;
      r2_ph <= r1_ph;  r2_g <= r1_g;  r2_cg <= r1_cg;
      //  rows >= m and tiles past the last written column read as zero
      rd_w <= !r1_rd ? 256'd0 : (r1_bank ? rq1 : rq0);
    end
  end

  // ---- reshape in: row words -> one column of 32 rows per clock ----
  wire         ti_v;
  wire [255:0] ti_line;
  wl_tpose32 u_tin (.clk(clk), .rst_n(rst_n), .step(r2_v), .in_line(rd_w),
                    .out_v(ti_v), .out_line(ti_line));
  //  tag of the tile RESIDENT in the transposer = the one draining now
  reg          rt_real;
  reg  [1:0]   rt_ph;  reg [3:0] rt_g, rt_cg;
  reg  [4:0]   ti_i;                       // line index of the step
  reg          d_v;                        // aligned with ti_line
  reg  [1:0]   d_ph;  reg [3:0] d_cg;  reg [4:0] d_i;
  always @(posedge clk) begin
    if (!rst_n) begin
      rt_real <= 1'b0; ti_i <= 5'd0; d_v <= 1'b0;
    end else begin
      d_v <= r2_v && rt_real;
      d_ph <= rt_ph;  d_cg <= rt_cg;  d_i <= ti_i;
      if (r2_v) begin
        ti_i <= ti_i + 5'd1;
        if (ti_i == 5'd31) begin
          rt_real <= !r2_dmy;
          rt_ph <= r2_ph;  rt_g <= r2_g;  rt_cg <= r2_cg;
        end
      end
    end
  end

  // ---- 32 softmax lanes ----
  wire [8:0]  d_k     = {d_cg, 5'd0} + d_i;
  wire        c_kv    = (d_k < m_q);
  wire        c_first = (d_k == 9'd0);
  wire        c_last  = (d_k + 9'd1 == m_q);
  wire [31:0] l_ov;
  wire [255:0] l_prob;
  genvar ln;
  generate
    for (ln = 0; ln < 32; ln = ln + 1) begin : G_LANE
      wl_softmax_lane #(.CZW(CZW)) u_lane (
        .clk(clk), .c_v(d_v), .c_ph(d_ph), .c_kv(c_kv),
        .c_first(c_first), .c_last(c_last), .cz(cz_q),
`ifdef SMX_TABLE
        .tw_en(tw_en), .tw_addr(tw_addr), .tw_data(tw_data),
`endif
        .code(ti_line[ln*8 +: 8]),
        .o_v(l_ov[ln]), .o_prob(l_prob[ln*8 +: 8]));
    end
  endgenerate

  // ---- reshape out: OUT columns -> row words; flush at head end ----
  //  out tiles arrive in (g, cg) order, 32 contiguous columns each
  reg  [4:0]   oi;
  reg  [3:0]   og, ocg;
  reg          fl_run;
  reg  [5:0]   fl_cnt;
  wire         to_step = l_ov[0] || fl_run;
  wire [255:0] to_in   = fl_run ? 256'd0 : l_prob;
  wire         to_v;
  wire [255:0] to_line;
  wl_tpose32 u_tout (.clk(clk), .rst_n(rst_n), .step(to_step), .in_line(to_in),
                     .out_v(to_v), .out_line(to_line));
  reg          ot_real;  reg [3:0] ot_g, ot_cg;
  reg  [4:0]   to_i;
  reg          e_v;  reg [3:0] e_g, e_cg;  reg [4:0] e_i;
  reg  [2:0]   fin;
  wire [8:0]   e_row = {e_g, 5'd0} + e_i;
  always @(posedge clk) begin
    if (!rst_n) begin
      oi <= 0; og <= 0; ocg <= 0; fl_run <= 1'b0; fl_cnt <= 0;
      ot_real <= 1'b0; to_i <= 0; e_v <= 1'b0; pw_en <= 1'b0; fin <= 0;
      smx_busy <= 1'b0; smx_ready <= 5'd0;
    end else begin
      if (smx_go) begin oi <= 0; og <= 0; ocg <= 0; end
      // out-tile bookkeeping (lane outputs)
      if (l_ov[0]) begin
        oi <= oi + 5'd1;
        if (oi == 5'd31) begin
          if (ocg + 4'd1 == nt) begin
            ocg <= 4'd0;
            if (og + 4'd1 == ng) begin og <= 4'd0; fl_run <= 1'b1; fl_cnt <= 0; end
            else og <= og + 4'd1;
          end else ocg <= ocg + 4'd1;
        end
      end
      if (fl_run) begin
        fl_cnt <= fl_cnt + 6'd1;
        if (fl_cnt == 6'd31) fl_run <= 1'b0;
      end
      // resident tag of the output transposer
      e_v <= to_step && ot_real;
      e_g <= ot_g;  e_cg <= ot_cg;  e_i <= to_i;
      if (to_step) begin
        to_i <= to_i + 5'd1;
        if (to_i == 5'd31) begin
          ot_real <= !fl_run;
          ot_g <= og;  ot_cg <= ocg;
        end
      end
      // probs write (aligned with to_line)
      pw_en   <= e_v && (e_row < m_q);
      pw_bank <= e_cg[0];
      pw_addr <= e_row * FH + e_cg[3:1];
      pw_data <= to_line;
      // head completion: flush done + write pipeline drained
      fin <= {fin[1:0], (fl_run && fl_cnt == 6'd31)};
      if (smx_go) smx_busy <= 1'b1;
      if (fin[2]) smx_busy <= 1'b0;
      if (smx_clear) smx_ready <= 5'd0;
      else if (fin[2]) smx_ready <= smx_ready + 5'd1;
    end
  end

`ifndef SYNTHESIS
  always @(posedge clk) if (rst_n && smx_go) begin
`ifndef SMX_TABLE
    if (smx_busy || run)
`else
    if (smx_busy || run || fill_run)
`endif
      $display("ERROR wl_softmax: smx_go while busy (t=%0t)", $time);
    if (cz_in <= 0 || cz_in >= (64'sd1 <<< (CZW-1)))
      $display("ERROR wl_softmax: cz %0d outside (0, 2^%0d)", cz_in, CZW-1);
    if (m_cur > MTOK || m_cur == 0)
      $display("ERROR wl_softmax: m_cur %0d", m_cur);
  end
`endif
endmodule
