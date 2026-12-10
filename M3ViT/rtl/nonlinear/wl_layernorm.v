// ============================================================================
//  wl_layernorm.v -- LayerNorm block WITH the residual buffer inside it
//  (reference design, Sec. II-A and Sec. VI: the residual buffer sits in the
//  LayerNorm module, holds the FM data for the shortcut addition and the
//  layer normalization, and is updated by parallel adders).
//
//  Contents: the stream-fed LayerNorm (wl_ln_stats, NT x wl_ln_tail,
//  wl_ln_apply) and ONE copy of the residual stream x (MTOK x D u8).
//
//  ONE COPY IS ENOUGH because the residual update is IN PLACE: RES reads
//  x[t][s] (old) and writes x[t][s] (new) a few cycles later, in the same
//  (t, s) order, so no address is read after it was rewritten. With the
//  token merge on, write index i trails read indices 2i, 2i+1 >= i, which
//  is in-place safe too.
//  PORTS: one write (initial load | RES, never together: sim check below),
//  one read (RES operand | Y readout). The LN does not read the buffer: it
//  takes its rows from the write stream.
//  Read latency 1 (registered).
// ============================================================================
`include "vit_wl_params.vh"

module wl_layernorm #(
  parameter D     = `VIT_D,
  parameter LANES = 32,
  parameter CW    = 9,
  parameter MTOK  = `VIT_TOKENS
)(
  input  wire                     clk,
  input  wire                     rst_n,
  input  wire [8:0]               m_cur,
  // ---- LN control ----
  input  wire                     ln_go,
  input  wire [8:0]               res_tok,
  input  wire                     gate_res,
  input  wire                     res_busy,       // the residual drain that feeds the stream
  input  wire signed [15:0]       ln_zp_in,
  output reg                     ln_busy,
  input  wire signed [15:0]       ln_m0,
  input  wire        [5:0]        ln_sh,
  input  wire signed [15:0]       ln_zp,
  input  wire [LANES*18-1:0]      ln_gamma,
  input  wire [LANES*32-1:0]      ln_beta,
  input  wire [LANES*2-1:0]       ln_alpha_st,
  input  wire [LANES*2-1:0]       ln_alpha_ap,
  output wire [5:0]               ln_st_beat,
  output wire [5:0]               ln_beat,
  // ---- LN output -> FM buffer ----
  output reg                     ln_wr_en,
  output reg  [8:0]               ln_wr_tok,
  output reg  [5:0]               ln_wr_sub,
  output reg  [LANES*8-1:0]       ln_wr_row,
  // ---- residual buffer ----
  input  wire                     ld_en,          // initial token load
  //  ld_ln = 1: the host load IS the LN-1 input (layer-0 x). ld_ln = 0
  //  (run_front): the load is the position embedding the front residual adds
  //  to; LN1 of layer 0 then takes its stats from that residual stream. The
  //  gate keeps the position load from starting an LN pass: the apply of
  //  such a pass would write FM-buffer region A while the host loads the
  //  patches there.
  input  wire                     ld_ln,
  input  wire [8:0]               ld_tok,
  input  wire [5:0]               ld_sub,
  input  wire [LANES*8-1:0]       ld_row,
  input  wire                     rs_rd_en,       // RES operand (old x)
  input  wire [8:0]               rs_rd_tok,
  input  wire [5:0]               rs_rd_sub,
  output wire [LANES*8-1:0]       rs_rd_row,
  input  wire                     rs_wr_en,       // RES result (new x)
  input  wire [8:0]               rs_wr_tok,
  input  wire [5:0]               rs_wr_sub,
  input  wire [LANES*8-1:0]       rs_wr_row,
  input  wire                     y_rd_en,        // final readout
  input  wire [8:0]               y_rd_tok,
  input  wire [5:0]               y_rd_sub,
  output wire [LANES*8-1:0]       y_row
);
  localparam integer DW = D / LANES;              // lane-groups per token (24 for D = 768)

  // ---------------- STREAM-FED LayerNorm -----------------------------------
  //  The LN input rows arrive HERE as the residual (or the host load) writes
  //  them (x_we/x_wa/x_wd below, token-major, sub 0..DW-1, no back-pressure).
  //  The block:
  //    1. feeds every written row to ONE shared stats pipeline (wl_ln_stats),
  //       recentered u8 - ln_zp_in, with the PTF alpha_st of the pass that
  //       FOLLOWS this residual (provider "next-pass" view);
  //    2. hands each token's (sum_ca, sum_x2) to one of NT rotating tail FSMs
  //       (wl_ln_tail). NT is set so that a tail finishes its token before
  //       its next token arrives. The tail writes mean and inv_std (mantissa
  //       and exponent) into stat_mem[t] and sets ready[t];
  //    3. keeps the rows in an RS-slot ring (slot = low bits of the token
  //       index); the apply engine (contract: ln_beat one cycle ahead, gamma/
  //       beta/alpha_ap sync-read by the provider) runs token t as soon as
  //       ready[t], through wl_ln_apply with ap_mean = stat_mem[t] at s1, the
  //       inv_std mantissa one cycle later at s2 and the exponent at s3.
  //  Ring safety (no back-pressure on the stream): token t+RS overwrites the
  //  slot of token t, so apply(t) has to end before that write.
  //  Sim check below flags any write into the slot being applied.
  //  ln_busy: from the first row of a pass until the last ln_wr; the pass ends
  //  when the stream source is idle (!res_busy for RES, or the host load's
  //  m_cur tokens for gate_res=0) and every received token is written.
  //  ln_go is a no-op: the sequencer (S_LNW) only waits for !ln_busy.
  //  NT follows the token interval. Tokens reach the stats unit every LN_IV cycles (one row per
  //  2 cycles under LN16 / RES16, else 1 per cycle); a tail has to finish its 61-cycle slow path
  //  before its next token: NT*LN_IV > 61. ViT-B (LN_IV = 48) and ViT-S (24) give NT = 3;
  //  ViT-Tiny (DW = 6, LN_IV = 12) gives NT = 6 (6 x 12 = 72 > 61).
`ifdef LN16
  localparam integer LN_IV = 2*DW;
`else
  localparam integer LN_IV = DW;
`endif
  localparam integer NT_N = (62 + LN_IV - 1) / LN_IV;
  localparam integer NT = (NT_N < 3) ? 3 : NT_N;  // rotating tails (table tail 30 cycles fast / 61 slow path)
  //  The ring depth follows DW. Under LN16 the apply takes 2*DW+1 cycles per token against a
  //  2*DW-cycle stream -> lag ~ (MTOK + 61-cycle tail) / (2*DW) tokens: ViT-B ~5, ViT-S ~11,
  //  ViT-Tiny ~22 (more than 16 slots). DW >= 12 uses RS = 16; DW < 12 uses RS = 64 ->
  //  64 x 6 = 384 rows, the same ring storage as ViT-B.
  localparam integer RSB = (DW >= 12) ? 4 : 6;
  localparam integer RS = 1 << RSB;             // ring slots (tokens)
  wire        stv, stf, apv, ov;
  wire [LANES*8-1:0]  out_row;
  wire [LANES*CW-1:0] st_row, ap_row;

  //  u8 -> 9-bit signed recenter (u8 - zp_in), both feeds
  function [LANES*CW-1:0] recenter;
    input [LANES*8-1:0] r8;
    integer k;
    begin
      for (k = 0; k < LANES; k = k + 1)
        recenter[k*CW +: CW] = $signed({1'b0, r8[k*8 +: 8]}) - ln_zp_in;
    end
  endfunction

  // ---- stream tap: the write stream of xbuf (declared below) ----
  wire        x_we;  wire [8:0] x_wtok;  wire [5:0] x_wsub;  wire [LANES*8-1:0] x_wd;
  reg         s_v;   reg [8:0] s_tok;    reg [5:0] s_sub;    reg [LANES*8-1:0] s_row;
  reg         pass_run;                          // a pass is in flight
  reg  [8:0]  n_seen;                            // tokens whose last row arrived
  (* ram_style = "block" *) reg [LANES*8-1:0] ring [0:RS*DW-1];
  //  ln_st_beat (live beat for the alpha_st sync-read) = the sub of the row
  //  that will be presented NEXT cycle = the live write sub
  //  x_st: the rows that are LN input (every RES write; the host load only
  //  when ld_ln). xbuf itself is written on every x_we.
  wire        x_st = x_we & (rs_wr_en | ld_ln);
  assign ln_st_beat = x_st ? x_wsub : 6'd0;
  always @(posedge clk) begin
    s_v   <= x_st;  s_tok <= x_wtok;  s_sub <= x_wsub;  s_row <= x_wd;
    if (x_st) ring[x_wtok[RSB-1:0]*DW + x_wsub] <= x_wd;
  end
  assign stv    = s_v;
  assign stf    = s_v && (s_sub == 6'd0);
  assign st_row = recenter(s_row);

  wire                 acc_v;
  wire signed [22:0]   acc_ca;
  wire signed [42:0]   acc_x2;
  wl_ln_stats #(.D(D), .LANES(LANES), .CW(CW)) u_st (
    .clk(clk), .rst_n(rst_n),
    .st_valid(stv), .st_first(stf), .st_row(st_row), .st_alpha(ln_alpha_st),
    .acc_valid(acc_v), .acc_sum_ca(acc_ca), .acc_sum_x2(acc_x2));

  // ---- NT rotating tails: token t -> tail t % NT; (mean, inv_std) -> stat_mem ----
  reg  [8:0]  acc_tok;                           // token of the sums in flight
  reg  [3:0]  t_sel;                             // next tail to fire (counts 0..NT-1); 4 bits (NT <= 16)
  reg  [8:0]  t_tok [0:NT-1];                    // token each tail works on
  wire [NT-1:0] t_go, t_busy, t_done;
  wire signed [17:0] t_mean [0:NT-1];
  wire signed [29:0] t_inv  [0:NT-1];            // (not used by the apply)
  wire        [9:0]  t_m    [0:NT-1];            // inv_std mantissa
  wire        [4:0]  t_e    [0:NT-1];            // inv_std exponent
  reg  [32:0] stat_mem [0:MTOK-1];               // {mean[17:0], e[4:0], m[9:0]}
  reg  [MTOK-1:0] ready;
  genvar gt;
  generate for (gt = 0; gt < NT; gt = gt + 1) begin : G_TAIL
    assign t_go[gt] = acc_v && (t_sel == gt);
    wl_ln_tail #(.D(D)) u_tail (
      .clk(clk), .rst_n(rst_n), .go(t_go[gt]), .in_sum_ca(acc_ca), .in_sum_x2(acc_x2),
      .busy(t_busy[gt]), .done(t_done[gt]), .mean(t_mean[gt]), .inv_std(t_inv[gt]),
      .inv_m(t_m[gt]), .inv_e(t_e[gt]));
    always @(posedge clk) if (t_go[gt]) t_tok[gt] <= acc_tok;
  end endgenerate
  //  ONE write port into stat_mem, so that it maps to a RAM. Tails fire one
  //  token interval apart, so at most one t_done per cycle is expected
  //  (checked in sim); a priority encoder picks it.
  reg         sm_we;  reg [8:0] sm_wa;  reg [32:0] sm_wd;
  integer sq;
  always @* begin
    sm_we = 1'b0; sm_wa = 9'd0; sm_wd = 33'd0;
    for (sq = 0; sq < NT; sq = sq + 1)
      if (t_done[sq]) begin sm_we = 1'b1; sm_wa = t_tok[sq]; sm_wd = {t_mean[sq], t_e[sq], t_m[sq]}; end
  end
  always @(posedge clk) if (sm_we) stat_mem[sm_wa] <= sm_wd;
`ifndef SYNTHESIS
  integer sqc, sqn;
  always @(posedge clk) if (rst_n) begin
    sqn = 0; for (sqc = 0; sqc < NT; sqc = sqc + 1) sqn = sqn + t_done[sqc];
    if (sqn > 1) $display("ERROR wl_layernorm: two tails done in the same cycle (t=%0t)", $time);
  end
`endif
`ifndef SYNTHESIS
  always @(posedge clk) if (rst_n && acc_v && t_busy[t_sel] && !t_go[t_sel])   // busy includes go itself
    $display("ERROR wl_layernorm: tail %0d still busy when token %0d arrives (t=%0t)", t_sel, acc_tok, $time);
`endif

  // ---- apply engine + in-order collector ----
  reg         ap_run;  reg [8:0] ap_tok;  reg [5:0] ap_cnt;
  reg         ap_v_r;  reg [LANES*8-1:0] ap_row_r;   // RAW ring row (BRAM output reg); recentered below
`ifdef LN16
  reg         ap_ph;                             // which half is presented next
`endif
  reg  signed [17:0] ap_mean_r;
  reg  [9:0]  ap_m_r, ap_m_q;                    // mantissa (s2 timing = one cycle behind mean)
  reg  [4:0]  ap_e_r, ap_e_q, ap_e_q2;           // exponent (s3 timing = two cycles behind mean)
  reg         ln_run;  reg [19:0] gcol;  reg [8:0] col_tok;  reg [5:0] col_sub;
  reg  [8:0]  n_tot;                             // tokens of this pass (latched at end)
  reg         n_known;
  wire [19:0] gtot = n_tot * DW;
  assign ln_beat = ap_run ? ap_cnt : 6'd0;     // live beat, one cycle ahead (sync-read contract)
  wire [32:0] stat_rd = stat_mem[ap_tok];
`ifndef SYNTHESIS
  always @(posedge clk) if (rst_n && x_st && ap_run && (x_wtok[RSB-1:0] == ap_tok[RSB-1:0]) && (x_wtok != ap_tok))
    $display("ERROR wl_layernorm: ring overrun -- token %0d written into the slot of token %0d being applied (t=%0t)", x_wtok, ap_tok, $time);
`endif
  assign apv    = ap_v_r;
  assign ap_row = recenter(ap_row_r);          // recentered after the ring output register
`ifdef LN16
  //  LN16: the apply runs HL = LANES/2 lanes. Every 32-lane beat is
  //  presented twice (ap_h_r = 0: lanes 0..HL-1, 1: lanes HL..LANES-1) with
  //  ap_cnt held, so the provider's gamma/beta/alpha_ap sync-read (ln_beat)
  //  returns the same beat on both cycles. The pipeline keeps order, so the
  //  halves come back low, high, low, ...; oh tracks which, lo_q holds the low
  //  half, and the collector sees ONE 32-lane row per beat.
  //  Per-lane arithmetic is the same as at full width -> bit-exact. A token
  //  takes 2*DW+1 cycles (49 for ViT-B). Against a 48-cycle/token stream
  //  (RES16, or the host load at one row per 2 beats) the apply lags
  //  ~1 cycle/token (~197 per pass) inside the ~600-cycle ring slack; a
  //  1-row/cycle source would overrun the ring.
  //  The trailing final-LN pass ends ~300 cycles after S_ENDW's done. A new
  //  host x-load inside that window would join that pass; the y-readout takes
  //  thousands of cycles, so this window is not reached.
`ifndef RES_TM
  LN16_needs_RES16_or_RES8 cfg_error ();   // elaboration error by design
`endif
  localparam integer HL = LANES / 2;
  reg               ap_h_r;
  wire              ov_h;
  wire [HL*8-1:0]   out_h;
  reg               oh;
  reg  [HL*8-1:0]   lo_q;
  wl_ln_apply #(.LANES(HL), .CW(CW)) u_ap (
    .clk(clk), .rst_n(rst_n), .ln_m0(ln_m0), .ln_sh(ln_sh), .ln_zp(ln_zp),
    .gamma_flat(ap_h_r ? ln_gamma[HL*18 +: HL*18] : ln_gamma[0 +: HL*18]),
    .beta_flat (ap_h_r ? ln_beta [HL*32 +: HL*32] : ln_beta [0 +: HL*32]),
    .ap_mean(ap_mean_r), .ap_inv_m(ap_m_q), .ap_inv_e(ap_e_q2),
    .ap_valid(apv),
    .ap_row    (ap_h_r ? ap_row     [HL*CW +: HL*CW] : ap_row     [0 +: HL*CW]),
    .ap_alpha  (ap_h_r ? ln_alpha_ap[HL*2  +: HL*2]  : ln_alpha_ap[0 +: HL*2]),
    .out_valid(ov_h), .out_row(out_h));
  always @(posedge clk) begin
    if (!rst_n) oh <= 1'b0;
    else if (ov_h) begin
      oh <= ~oh;
      if (!oh) lo_q <= out_h;
    end
  end
  assign ov      = ov_h && oh;
  assign out_row = {out_h, lo_q};
`else
  wl_ln_apply #(.LANES(LANES), .CW(CW)) u_ap (
    .clk(clk), .rst_n(rst_n), .ln_m0(ln_m0), .ln_sh(ln_sh), .ln_zp(ln_zp),
    .gamma_flat(ln_gamma), .beta_flat(ln_beta),
    .ap_mean(ap_mean_r), .ap_inv_m(ap_m_q), .ap_inv_e(ap_e_q2),
    .ap_valid(apv), .ap_row(ap_row), .ap_alpha(ln_alpha_ap),
    .out_valid(ov), .out_row(out_row));
`endif

  //  pass bookkeeping: starts with the first row (tok 0, sub 0) seen while idle
  wire src_idle = gate_res ? !res_busy : (n_seen >= m_cur);
  always @(posedge clk) begin
    if (!rst_n) begin
      pass_run <= 0; n_seen <= 0; acc_tok <= 0; t_sel <= 0; ready <= 0;
      ap_run <= 0; ap_tok <= 0; ap_cnt <= 0; ap_v_r <= 0; ap_mean_r <= 0;
      ap_m_r <= 0; ap_m_q <= 0; ap_e_r <= 0; ap_e_q <= 0; ap_e_q2 <= 0;
      ln_run <= 0; ln_busy <= 0; gcol <= 0; col_tok <= 0; col_sub <= 0; n_tot <= 0; n_known <= 0;
      ln_wr_en <= 0; ln_wr_tok <= 0; ln_wr_sub <= 0; ln_wr_row <= 0;
    end else begin
      ln_wr_en <= 0; ap_v_r <= 0;
      ap_m_q  <= ap_m_r;                         // mantissa one cycle behind mean (s2 vs s1)
      ap_e_q  <= ap_e_r;  ap_e_q2 <= ap_e_q;     // exponent two cycles behind mean (s3)

      // ---- stream side ----
      if (x_st && x_wtok == 0 && x_wsub == 0 && !pass_run) begin
        pass_run <= 1; ln_busy <= 1; ln_run <= 1;
        n_seen <= 0; acc_tok <= 0; t_sel <= 0; ready <= 0;
        ap_run <= 0; ap_tok <= 0; ap_cnt <= 0;
        gcol <= 0; col_tok <= 0; col_sub <= 0; n_tot <= 0; n_known <= 0;
      end
      if (pass_run && x_st && x_wsub == DW-1) n_seen <= x_wtok + 9'd1;
      if (acc_v) begin acc_tok <= acc_tok + 9'd1; t_sel <= (t_sel == NT-1) ? 4'd0 : t_sel + 4'd1; end
      begin : RDY
        integer q;
        for (q = 0; q < NT; q = q + 1) if (t_done[q]) ready[t_tok[q]] <= 1'b1;
      end
      //  end of the source: latch the token count once the source is idle
      if (pass_run && !n_known && src_idle && n_seen != 0 && !(x_st)) begin
        n_tot <= n_seen; n_known <= 1;
      end

      // ---- apply: strictly in token order, one token at a time ----
      //  NO drain gate: the apply does not wait for the collector to drain token t-1
      //  before it starts token t. Such a wait costs ~12 cycles per token; the apply then
      //  falls behind the stream and the ring slot is overwritten. mean/inv_std are held
      //  in registers per token (ap_mean_r at s1, ap_m_q at s2, ap_e_q2 at s3), so tokens
      //  apply back-to-back.
      if (!ap_run && pass_run && ap_tok < n_seen && ready[ap_tok]) begin
        ap_run <= 1; ap_cnt <= 0;
`ifdef LN16
        ap_ph  <= 1'b0;
`endif
        ap_mean_r <= stat_rd[32:15]; ap_e_r <= stat_rd[14:10]; ap_m_r <= stat_rd[9:0];
      end else if (ap_run) begin
        ap_v_r   <= 1;
        ap_row_r <= ring[ap_tok[RSB-1:0]*DW + ap_cnt];
`ifdef LN16
        ap_h_r   <= ap_ph;                       // half presented with this beat
        ap_ph    <= ~ap_ph;
        if (ap_ph) begin                         // second half: advance the beat
          if (ap_cnt + 1 == DW) begin ap_run <= 0; ap_tok <= ap_tok + 9'd1; end
          else ap_cnt <= ap_cnt + 6'd1;
        end
`else
        if (ap_cnt + 1 == DW) begin ap_run <= 0; ap_tok <= ap_tok + 9'd1; end
        else ap_cnt <= ap_cnt + 6'd1;
`endif
      end

      // ---- output collector ----
      if (ln_run && ov) begin
        ln_wr_en  <= 1; ln_wr_tok <= col_tok; ln_wr_sub <= col_sub; ln_wr_row <= out_row;
        if (col_sub + 1 == DW) begin col_sub <= 0; col_tok <= col_tok + 9'd1; end
        else col_sub <= col_sub + 6'd1;
        gcol <= gcol + 20'd1;
      end
      if (pass_run && n_known && gcol == gtot) begin
        pass_run <= 0; ln_run <= 0; ln_busy <= 0;
      end
    end
  end

  // ---------------- residual buffer: one copy, in-place update ----------
  (* ram_style = "block" *) reg [LANES*8-1:0] xbuf [0:MTOK*DW-1];
  assign      x_we   = ld_en | rs_wr_en;
  assign      x_wtok = ld_en ? ld_tok : rs_wr_tok;
  assign      x_wsub = ld_en ? ld_sub : rs_wr_sub;
  wire [19:0] x_wa   = x_wtok*DW + x_wsub;
  assign      x_wd   = ld_en ? ld_row : rs_wr_row;
  //  the LN does not read xbuf (its rows come from the stream ring)
  wire        x_re = y_rd_en | rs_rd_en;
  wire [19:0] x_ra = rs_rd_en ? (rs_rd_tok*DW + rs_rd_sub) : (y_rd_tok*DW + y_rd_sub);
  reg  [LANES*8-1:0] x_q;
  always @(posedge clk) begin
    if (x_we) xbuf[x_wa] <= x_wd;
    if (x_re) x_q <= xbuf[x_ra];
  end
  assign rs_rd_row = x_q;
  assign y_row     = x_q;

`ifndef SYNTHESIS
  always @(posedge clk) if (rst_n) begin
    if (ld_en && rs_wr_en)
      $display("ERROR wl_layernorm: load and RES write together (t=%0t)", $time);
  end
`endif
endmodule
