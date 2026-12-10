// ============================================================================
//  tb_engine_chain.v -- 12-layer chain test bench of the ViT-B engine
//  (wl_accel_core, without the AXI wrapper). The test bench is the weight
//  provider, the requant constant provider and the LN / residual constant
//  provider of the engine:
//    * vectors from rtl_vec_c (run_chain.sh links it to the vector set
//      written by golden/gen_vectors.py)
//    * u8 activations, global FM recenter in the DUT, zp128 Q/K/V capture
//    * per-layer constants on live ports (ln zp/zpin/alpha, sx requant, cz, res)
//    * GELU LUT loaded with the ^0x80 index permutation (u8-indexed content
//      through the DUT's {~msb,low7} offset-binary lookup)
//  Checks per layer: LN1 output (u8) + layer output Y (u8) vs the vector set.
//  Also reports the total cycle count (the ms value on that line is computed
//  for a 300 MHz clock).
// ============================================================================
`timescale 1ns/1ps
`include "vit_wl_params.vh"

// ---- LN constants: the LN block takes its statistics from the residual stream and applies
//      behind it, so the LN constants show the NEXT pass while a residual drains (as the
//      constant provider of wl_system does): front RES1 -> LN1 of layer 0; RES1 -> LN2 of
//      this layer; RES2 -> LN1 of layer+1 (set loaded into the ln1n_* arrays at RES2 entry)
//      or the final LN (b_cons / lnf_*) after layer 11.
module tb_engine_chain;
  localparam BP=16, R=4, C=`WL_C, MT=256, NSMX=8;   // C = WL_C of vit_wl_params.vh
  localparam M=197, D=768, DA=768, DFF=3072, HEADS=12, DH=64;
  localparam A_W=`A_W, LANES=32;
  localparam integer DW = D/LANES;
  localparam NL = 12;
  //  TAIL RUN (-d LAYER_START=k): the DUT runs layers k..11 only (NLAYERS
  //  overridden by defparam below, NO RTL change); its layer 0 is absolute
  //  layer k, fed with L(k-1)'s golden output. cur_layer below is ABSOLUTE.
`ifdef LAYER_START
  localparam LS = `LAYER_START;
`else
  localparam LS = 0;
`endif
  //  LAYER SLICE (-d LAYER_COUNT=n): run layers LS..LS+n-1 only. Slices run in
  //  parallel; each starts from the golden output of the previous layer, so a
  //  per-layer verdict equals the chain's (deterministic RTL, identical input
  //  when the previous layer is bit-exact). NOT covered: layer handovers
  //  (gate_res, constant pages) -- keep one full chain for those.
`ifdef LAYER_COUNT
  localparam LE = LS + `LAYER_COUNT;
`else
  localparam LE = NL;
`endif

  reg clk = 0, rst_n = 0;
  always #1.665 clk = ~clk;

  // ---------------- per-layer vectors ------------------------------------
  reg [7:0]  wq [0:D*DA-1];  reg [7:0] wk [0:D*DA-1];  reg [7:0] wv [0:D*DA-1];
  reg [7:0]  wo [0:DA*D-1];  reg [7:0] w1 [0:D*DFF-1]; reg [7:0] w2 [0:DFF*D-1];
  reg [15:0] wq_m0[0:DA-1];  reg [5:0] wq_sh[0:DA-1];  reg [31:0] wq_bs[0:DA-1];
  reg [15:0] wk_m0[0:DA-1];  reg [5:0] wk_sh[0:DA-1];  reg [31:0] wk_bs[0:DA-1];
  reg [15:0] wv_m0[0:DA-1];  reg [5:0] wv_sh[0:DA-1];  reg [31:0] wv_bs[0:DA-1];
  reg [15:0] wo_m0[0:D-1];   reg [5:0] wo_sh[0:D-1];   reg [31:0] wo_bs[0:D-1];
  reg [15:0] w1_m0[0:DFF-1]; reg [5:0] w1_sh[0:DFF-1]; reg [31:0] w1_bs[0:DFF-1];
  reg [15:0] w2_m0[0:D-1];   reg [5:0] w2_sh[0:D-1];   reg [31:0] w2_bs[0:D-1];
  reg [17:0] ln1_g[0:D-1];   reg [31:0] ln1_b[0:D-1];  reg [1:0] ln1_a[0:D-1];
  reg [17:0] ln2_g[0:D-1];   reg [31:0] ln2_b[0:D-1];  reg [1:0] ln2_a[0:D-1];
  reg [1:0]  r1_ao[0:D-1];   reg [1:0] r1_an[0:D-1];
  reg [1:0]  r2_ao[0:D-1];   reg [1:0] r2_an[0:D-1];
  reg [7:0]  gelu_tab[0:255];
  reg [7:0]  ygold  [0:M*D-1];
  reg [7:0]  l1gold [0:M*D-1];

  // shared
  reg [7:0]  g_x [0:M*D-1];
  reg [15:0] lc_ln1_m0[0:NL-1]; reg [5:0]  lc_ln1_sh[0:NL-1];
  reg [15:0] lc_ln1_zp[0:NL-1]; reg [15:0] lc_ln1_zpin[0:NL-1];
  reg [15:0] lc_ln2_m0[0:NL-1]; reg [5:0]  lc_ln2_sh[0:NL-1];
  reg [15:0] lc_ln2_zp[0:NL-1]; reg [15:0] lc_ln2_zpin[0:NL-1];
  reg [15:0] lc_sx_m0[0:NL-1];  reg [5:0]  lc_sx_sh[0:NL-1];
  reg [15:0] lc_sx_zp[0:NL-1];
  reg [31:0] lc_cz_lo[0:NL-1];  reg [31:0] lc_cz_hi[0:NL-1];
  reg [15:0] lc_ctx_m0[0:NL-1]; reg [5:0]  lc_ctx_sh[0:NL-1];
  reg [15:0] lc_ctx_zp[0:NL-1];
  reg [15:0] lc_zqkv[0:NL-1];   reg [15:0] lc_zwo[0:NL-1];
  reg [15:0] lc_zfc2[0:NL-1];
  reg [17:0] lc_r1_m0a[0:NL-1]; reg [17:0] lc_r1_m0b[0:NL-1];
  reg [5:0]  lc_r1_ts[0:NL-1];
  reg [15:0] lc_r1_zpo[0:NL-1]; reg [15:0] lc_r1_zpy[0:NL-1];
  reg [15:0] lc_r1_zpn[0:NL-1];
  reg [17:0] lc_r2_m0a[0:NL-1]; reg [17:0] lc_r2_m0b[0:NL-1];
  reg [5:0]  lc_r2_ts[0:NL-1];
  reg [15:0] lc_r2_zpo[0:NL-1]; reg [15:0] lc_r2_zpy[0:NL-1];
  reg [15:0] lc_r2_zpn[0:NL-1];

  reg [8*80:1] fp;
  //  ===== front/back vectors (rtl_vec_c/FRONT, rtl_vec_c/BACK) =====
  reg [7:0]  f_pix [0:M*D-1];  reg [7:0] f_pos [0:M*D-1];  reg [7:0] f_embed [0:M*D-1];
  reg [17:0] f_cons [0:6];     reg [1:0] f_ao [0:D-1];      reg [1:0] f_an [0:D-1];
  reg [7:0]  wpe [0:D*D-1];    reg [15:0] wpe_m0 [0:D-1];  reg [5:0] wpe_sh [0:D-1];
  reg [31:0] wpe_bs [0:D-1];
  reg [17:0] lnf_g [0:D-1];    reg [31:0] lnf_b [0:D-1];    reg [1:0] lnf_a [0:D-1];
  reg [15:0] b_cons [0:4];     reg [7:0] lnf_gold [0:M*D-1];
  reg [7:0]  whead [0:D*1000-1]; reg [15:0] wh_m0 [0:999]; reg [5:0] wh_sh [0:999];
  reg [31:0] wh_bs [0:999];    reg [7:0] logits_gold [0:999];
  task load_front_back;
    begin
      $readmemh("rtl_vec_c/FRONT/pix_u8.memh", f_pix);
      $readmemh("rtl_vec_c/FRONT/pos_u8.memh", f_pos);
      $readmemh("rtl_vec_c/FRONT/embed_gold.memh", f_embed);
      $readmemh("rtl_vec_c/FRONT/front_consts.memh", f_cons);
      $readmemh("rtl_vec_c/FRONT/res0_ao.memh", f_ao);
      $readmemh("rtl_vec_c/FRONT/res0_an.memh", f_an);
      $readmemh("rtl_vec_c/FRONT/wpe.memh", wpe);
      $readmemh("rtl_vec_c/FRONT/wpe_m0.memh", wpe_m0);
      $readmemh("rtl_vec_c/FRONT/wpe_sh.memh", wpe_sh);
      $readmemh("rtl_vec_c/FRONT/wpe_bias.memh", wpe_bs);
      $readmemh("rtl_vec_c/BACK/lnf_g.memh", lnf_g);
      $readmemh("rtl_vec_c/BACK/lnf_b.memh", lnf_b);
      $readmemh("rtl_vec_c/BACK/lnf_a.memh", lnf_a);
      $readmemh("rtl_vec_c/BACK/back_consts.memh", b_cons);
      $readmemh("rtl_vec_c/BACK/lnf_gold.memh", lnf_gold);
      $readmemh("rtl_vec_c/BACK/whead.memh", whead);
      $readmemh("rtl_vec_c/BACK/whead_m0.memh", wh_m0);
      $readmemh("rtl_vec_c/BACK/whead_sh.memh", wh_sh);
      $readmemh("rtl_vec_c/BACK/whead_bias.memh", wh_bs);
      $readmemh("rtl_vec_c/BACK/logits_gold.memh", logits_gold);
      if (f_pix[0] === 8'hxx || wpe[0] === 8'hxx || whead[0] === 8'hxx ||
          logits_gold[0] === 8'hxx || f_cons[0] === 18'hxxxxx) begin
        $display("FATAL: FRONT/BACK vectors did not load"); $fatal(1);
      end
    end
  endtask

  task load_layer; input integer li;
    begin
      $sformat(fp, "rtl_vec_c/L%02d/wq.memh", li);      $readmemh(fp, wq);
      $sformat(fp, "rtl_vec_c/L%02d/wk.memh", li);      $readmemh(fp, wk);
      $sformat(fp, "rtl_vec_c/L%02d/wv.memh", li);      $readmemh(fp, wv);
      $sformat(fp, "rtl_vec_c/L%02d/wo.memh", li);      $readmemh(fp, wo);
      $sformat(fp, "rtl_vec_c/L%02d/w1.memh", li);      $readmemh(fp, w1);
      $sformat(fp, "rtl_vec_c/L%02d/w2.memh", li);      $readmemh(fp, w2);
      $sformat(fp, "rtl_vec_c/L%02d/wq_m0.memh", li);   $readmemh(fp, wq_m0);
      $sformat(fp, "rtl_vec_c/L%02d/wq_sh.memh", li);   $readmemh(fp, wq_sh);
      $sformat(fp, "rtl_vec_c/L%02d/wq_bias.memh", li); $readmemh(fp, wq_bs);
      $sformat(fp, "rtl_vec_c/L%02d/wk_m0.memh", li);   $readmemh(fp, wk_m0);
      $sformat(fp, "rtl_vec_c/L%02d/wk_sh.memh", li);   $readmemh(fp, wk_sh);
      $sformat(fp, "rtl_vec_c/L%02d/wk_bias.memh", li); $readmemh(fp, wk_bs);
      $sformat(fp, "rtl_vec_c/L%02d/wv_m0.memh", li);   $readmemh(fp, wv_m0);
      $sformat(fp, "rtl_vec_c/L%02d/wv_sh.memh", li);   $readmemh(fp, wv_sh);
      $sformat(fp, "rtl_vec_c/L%02d/wv_bias.memh", li); $readmemh(fp, wv_bs);
      $sformat(fp, "rtl_vec_c/L%02d/wo_m0.memh", li);   $readmemh(fp, wo_m0);
      $sformat(fp, "rtl_vec_c/L%02d/wo_sh.memh", li);   $readmemh(fp, wo_sh);
      $sformat(fp, "rtl_vec_c/L%02d/wo_bias.memh", li); $readmemh(fp, wo_bs);
      $sformat(fp, "rtl_vec_c/L%02d/w1_m0.memh", li);   $readmemh(fp, w1_m0);
      $sformat(fp, "rtl_vec_c/L%02d/w1_sh.memh", li);   $readmemh(fp, w1_sh);
      $sformat(fp, "rtl_vec_c/L%02d/w1_bias.memh", li); $readmemh(fp, w1_bs);
      $sformat(fp, "rtl_vec_c/L%02d/w2_m0.memh", li);   $readmemh(fp, w2_m0);
      $sformat(fp, "rtl_vec_c/L%02d/w2_sh.memh", li);   $readmemh(fp, w2_sh);
      $sformat(fp, "rtl_vec_c/L%02d/w2_bias.memh", li); $readmemh(fp, w2_bs);
      $sformat(fp, "rtl_vec_c/L%02d/ln1_g.memh", li);   $readmemh(fp, ln1_g);
      $sformat(fp, "rtl_vec_c/L%02d/ln1_b.memh", li);   $readmemh(fp, ln1_b);
      $sformat(fp, "rtl_vec_c/L%02d/ln1_a.memh", li);   $readmemh(fp, ln1_a);
      $sformat(fp, "rtl_vec_c/L%02d/ln2_g.memh", li);   $readmemh(fp, ln2_g);
      $sformat(fp, "rtl_vec_c/L%02d/ln2_b.memh", li);   $readmemh(fp, ln2_b);
      $sformat(fp, "rtl_vec_c/L%02d/ln2_a.memh", li);   $readmemh(fp, ln2_a);
      $sformat(fp, "rtl_vec_c/L%02d/res1_ao.memh", li); $readmemh(fp, r1_ao);
      $sformat(fp, "rtl_vec_c/L%02d/res1_an.memh", li); $readmemh(fp, r1_an);
      $sformat(fp, "rtl_vec_c/L%02d/res2_ao.memh", li); $readmemh(fp, r2_ao);
      $sformat(fp, "rtl_vec_c/L%02d/res2_an.memh", li); $readmemh(fp, r2_an);
      $sformat(fp, "rtl_vec_c/L%02d/gelu_tab.memh", li);$readmemh(fp, gelu_tab);
    end
  endtask

  // ---------------- DUT ----------------------------------------------------
  reg         start = 0, ld_en = 0, gl_lut_we = 0;
  //  front/back (patch embedding, classifier); off = encoder layers only
  reg  [1:0]  ld_dst = 2'd0;
  reg         run_front = 1'b0, run_back = 1'b0;
  wire [1:0]  phase;
  reg  [3:0]  merge_after = 4'd15;
  reg  [8:0]  ld_tok = 0;  reg [5:0] ld_sub = 0;
  reg  [LANES*8-1:0] ld_row = 0;
  reg  [7:0]  gl_lut_addr = 0, gl_lut_data = 0;
  reg         ws_valid = 1;
  reg  [BP*A_W-1:0] ws_a_row = 0;  reg [BP-1:0] ws_sf_row = 0;
  reg  [2*BP*16-1:0] prm_m0_in = 0; reg [2*BP*6-1:0] prm_sh_in = 0;
  reg  [2*BP*32-1:0] prm_bias_in = 0;
  reg  [LANES*18-1:0] ln_gamma;  reg [LANES*32-1:0] ln_beta;
  reg  [LANES*2-1:0]  ln_alpha_st, ln_alpha_ap, res_ao_r, res_an_r;
  wire busy, done, ws_pop;
  wire [2:0] prm_sel;  wire [6:0] prm_blk;
  wire [3:0] cur_layer_dut, cur_stage;  wire [8:0] m_cur;
  wire [3:0] cur_layer = cur_layer_dut + LS;
  wire [5:0] ln_beat, ln_st_beat, res_beat;
  wire       res_which_o;

  // per-layer constants on live ports
  reg  signed [15:0] ln_m0; reg [5:0] ln_sh;
  reg  signed [15:0] ln_zp, ln_zp_in;
  reg  signed [15:0] eng_zp_out;
  reg  signed [63:0] smx_cz;
  reg  signed [15:0] sx_m0_c; reg [5:0] sx_sh_c; reg signed [15:0] sx_zp_c;
  reg  signed [17:0] res_m0a, res_m0b; reg [5:0] res_ts;
  reg  signed [15:0] res_zpo, res_zpy, res_zpn;
  //  next-pass view of the LN constants (see the note above the module)
  wire [1:0] v_ph  = (phase == 2'd0 && cur_stage == 4'd8) ? 2'd1 :
                     (phase == 2'd1 && cur_stage == 4'd13 && cur_layer == 4'd11) ? 2'd2 : phase;
  wire       v_nxt = (phase == 2'd1 && cur_stage == 4'd13 && cur_layer != 4'd11);   // LN1 of layer+1
  wire [3:0] v_lay = v_nxt ? cur_layer + 4'd1 : cur_layer;
  wire       v_sel = (phase == 2'd1) && (cur_stage == 4'd8 || cur_stage == 4'd9);  // LN2 of this layer
  reg [17:0] ln1n_g [0:D-1];  reg [31:0] ln1n_b [0:D-1];  reg [1:0] ln1n_a [0:D-1];   // next layer's LN1 set
  always @* begin
    ln_m0    = (v_ph == 2'd2) ? $signed(b_cons[0]) :
               v_sel ? $signed(lc_ln2_m0[v_lay])
                     : $signed(lc_ln1_m0[v_lay]);
    ln_sh    = (v_ph == 2'd2) ? b_cons[1][5:0] :
               v_sel ? lc_ln2_sh[v_lay] : lc_ln1_sh[v_lay];
    ln_zp    = (v_ph == 2'd2) ? $signed(b_cons[2]) :
               v_sel ? $signed(lc_ln2_zp[v_lay])
                     : $signed(lc_ln1_zp[v_lay]);
    ln_zp_in = (v_ph == 2'd2) ? $signed(b_cons[3]) :
               v_sel ? $signed(lc_ln2_zpin[v_lay])
                     : $signed(lc_ln1_zpin[v_lay]);
    sx_m0_c  = $signed(lc_sx_m0[cur_layer]);
    sx_sh_c  = lc_sx_sh[cur_layer];
    sx_zp_c  = $signed(lc_sx_zp[cur_layer]);
    smx_cz   = $signed({lc_cz_hi[cur_layer], lc_cz_lo[cur_layer]});
    //  engine output zp per pass: Q/K/V + FC1 captured at zp128
    //  (offset-binary); ctx/Wo/FC2 at their true zp.
    case (cur_stage)
      4'd1, 4'd2, 4'd3, 4'd10: eng_zp_out = 16'sd128;
      4'd6:                    eng_zp_out = $signed(lc_ctx_zp[cur_layer]);
      4'd7:                    eng_zp_out = $signed(lc_zwo[cur_layer]);
      4'd12:                   eng_zp_out = $signed(lc_zfc2[cur_layer]);
      4'd14:                   eng_zp_out = $signed(f_cons[6][15:0]);   // patch embed
      4'd15:                   eng_zp_out = $signed(b_cons[4]);         // classifier
      default:                 eng_zp_out = 16'sd0;
    endcase
    if (phase == 2'd0) begin                       // front residual
      res_m0a = $signed(f_cons[0]);  res_m0b = $signed(f_cons[1]);
      res_ts  = f_cons[2][5:0];
      res_zpo = $signed(f_cons[3][15:0]); res_zpy = $signed(f_cons[4][15:0]);
      res_zpn = $signed(f_cons[5][15:0]);
    end else if (res_which_o) begin
      res_m0a = $signed(lc_r2_m0a[cur_layer]);
      res_m0b = $signed(lc_r2_m0b[cur_layer]);
      res_ts  = lc_r2_ts[cur_layer];
      res_zpo = $signed(lc_r2_zpo[cur_layer]);
      res_zpy = $signed(lc_r2_zpy[cur_layer]);
      res_zpn = $signed(lc_r2_zpn[cur_layer]);
    end else begin
      res_m0a = $signed(lc_r1_m0a[cur_layer]);
      res_m0b = $signed(lc_r1_m0b[cur_layer]);
      res_ts  = lc_r1_ts[cur_layer];
      res_zpo = $signed(lc_r1_zpo[cur_layer]);
      res_zpy = $signed(lc_r1_zpy[cur_layer]);
      res_zpn = $signed(lc_r1_zpn[cur_layer]);
    end
  end

  wire         kvo_tvalid, kvo_tlast;
  wire [255:0] kvo_tdata;
  reg          kvi_tvalid;
  reg  [255:0] kvi_tdata;
  wire         kvi_tready;

  wl_accel_core #(.BP(BP), .R(R), .C(C), .MT(MT), .MTOK(M), .D(D),
                 .D_ATTN(DA), .DFF(DFF), .HEADS(HEADS), .NSMX(NSMX),
                 .MAXBLK(DFF/(2*BP*C)), .LANES(LANES)) dut (   // 48 at C=2, 96 at C=1 (as wl_system derives it)
    .clk(clk), .rst_n(rst_n), .start(start), .merge_after(merge_after),
    .busy(busy), .done(done),
    .ws_valid(ws_valid), .ws_pop(ws_pop),
    .prm_ready(1'b1), .ws_ok(1'b1),
    .y_rd_en(1'b0), .y_rd_tok(9'd0), .y_rd_sub(6'd0), .y_rd_b(1'b0), .y_row(),
    .ws_a_row(ws_a_row), .ws_sf_row(ws_sf_row),
    .prm_m0_in(prm_m0_in), .prm_sh_in(prm_sh_in), .prm_bias_in(prm_bias_in),
    .prm_sel(prm_sel), .prm_blk(prm_blk),
    .res_m0(16'sd16384), .res_sh(6'd14),          // unused
    .ln_m0(ln_m0), .ln_sh(ln_sh),
    .ln_zp(ln_zp), .ln_zp_in(ln_zp_in),
    .ln_alpha_st(ln_alpha_st), .ln_alpha_ap(ln_alpha_ap),
    .eng_zp_out(eng_zp_out), .smx_cz(smx_cz),
    .sx_m0_c(sx_m0_c), .sx_sh_c(sx_sh_c), .sx_zp_c(sx_zp_c),
    .res_m0a(res_m0a), .res_m0b(res_m0b), .res_ts(res_ts),
    .res_zpo(res_zpo), .res_zpy(res_zpy), .res_zpn(res_zpn),
    .res_ao(res_ao_r), .res_an(res_an_r),
    .sc_m0(16'sd16384), .sc_ts(6'd15),            // unused
    .ln_gamma(ln_gamma), .ln_beta(ln_beta),
    .sx_lut_we(1'b0), .sx_lut_addr(11'd0), .sx_lut_data(32'd0),  // tied off
    .gl_lut_we(gl_lut_we), .gl_lut_addr(gl_lut_addr), .gl_lut_data(gl_lut_data),
    .ld_en(ld_en), .ld_tok(ld_tok), .ld_sub(ld_sub), .ld_row(ld_row),
    .ld_dst(ld_dst), .run_front(run_front), .run_back(run_back), .phase_o(phase),
    .cur_layer(cur_layer_dut), .cur_stage(cur_stage), .m_cur(m_cur),
    .ln_sel_o(), .ln_go_o(), .prm_addr_o(),
    .ln_beat(ln_beat), .ln_st_beat(ln_st_beat),
    .res_beat(res_beat), .res_which_o(res_which_o),
    //  K/V DRAM staging: the TB models the DDR below
    .kvo_tvalid(kvo_tvalid), .kvo_tready(1'b1), .kvo_tdata(kvo_tdata),
    .kvo_tlast(kvo_tlast),
    .kvi_tvalid(kvi_tvalid), .kvi_tready(kvi_tready), .kvi_tdata(kvi_tdata)
  );

`ifdef LAYER_START
  `define TB_SLICE
`endif
`ifdef LAYER_COUNT
  `define TB_SLICE
`endif
`ifdef TB_SLICE
  defparam dut.u_main.NLAYERS = LE - LS;
`endif

  // ======================================================================
  //  DDR MODEL. Records the kvo capture stream of the CURRENT layer
  //  (K plane then V plane, cg-major: beat n -> cg = n/m, tok = n%m).
  //  The weight provider below reads ddr_k / ddr_v to build the attention
  //  weight rows, as the PS does in the system.
  // ======================================================================
  reg [255:0] ddr_k [0:24*M-1];
  reg [255:0] ddr_v [0:24*M-1];
  integer     kvo_n;          // beat index within current plane
  reg         kvo_plane;      // 0 K, 1 V
  initial begin kvo_n = 0; kvo_plane = 0; end
  always @(posedge clk) if (kvo_tvalid) begin
    if (!kvo_plane) ddr_k[kvo_n] <= kvo_tdata;
    else            ddr_v[kvo_n] <= kvo_tdata;
    if (kvo_tlast) begin kvo_n <= 0; kvo_plane <= ~kvo_plane; end
    else           kvo_n <= kvo_n + 1;
  end

  //  No refill stream (kvi stays idle): the TB plays the PS by building
  //  the K^T / V weight rows from ddr_k / ddr_v in the weight provider.
  initial begin kvi_tvalid = 0; kvi_tdata = 0; end

  //  REGISTERED providers (sync-read contracts)
  integer gl_i;
  always @(posedge clk) begin
    for (gl_i = 0; gl_i < LANES; gl_i = gl_i + 1) begin
      ln_gamma[gl_i*18 +: 18] <= (v_ph == 2'd2) ? lnf_g[ln_beat*LANES + gl_i] :
                                 v_sel ? ln2_g[ln_beat*LANES + gl_i] :
                                 v_nxt ? ln1n_g[ln_beat*LANES + gl_i] : ln1_g[ln_beat*LANES + gl_i];
      ln_beta [gl_i*32 +: 32] <= (v_ph == 2'd2) ? lnf_b[ln_beat*LANES + gl_i] :
                                 v_sel ? ln2_b[ln_beat*LANES + gl_i] :
                                 v_nxt ? ln1n_b[ln_beat*LANES + gl_i] : ln1_b[ln_beat*LANES + gl_i];
      ln_alpha_ap[gl_i*2 +: 2] <= (v_ph == 2'd2) ? lnf_a[ln_beat*LANES + gl_i] :
                                  v_sel ? ln2_a[ln_beat*LANES + gl_i] :
                                  v_nxt ? ln1n_a[ln_beat*LANES + gl_i] : ln1_a[ln_beat*LANES + gl_i];
      ln_alpha_st[gl_i*2 +: 2] <= (v_ph == 2'd2) ? lnf_a[ln_st_beat*LANES + gl_i] :
                                  v_sel ? ln2_a[ln_st_beat*LANES + gl_i] :
                                  v_nxt ? ln1n_a[ln_st_beat*LANES + gl_i] : ln1_a[ln_st_beat*LANES + gl_i];
      res_ao_r[gl_i*2 +: 2] <= (phase == 2'd0) ? f_ao[res_beat*LANES + gl_i] :
                               res_which_o ? r2_ao[res_beat*LANES + gl_i]
                                           : r1_ao[res_beat*LANES + gl_i];
      res_an_r[gl_i*2 +: 2] <= (phase == 2'd0) ? f_an[res_beat*LANES + gl_i] :
                               res_which_o ? r2_an[res_beat*LANES + gl_i]
                                           : r1_an[res_beat*LANES + gl_i];
    end
  end

  // ---------------- weight provider ---------------------------------------
  integer ws_idx = 0;
  integer p_wsel, p_K, p_N;
  always @* begin
    case (cur_stage)
      1: begin p_wsel=0; p_K=D;   p_N=DA;  end
      2: begin p_wsel=1; p_K=D;   p_N=DA;  end
      3: begin p_wsel=2; p_K=D;   p_N=DA;  end
      7: begin p_wsel=3; p_K=DA;  p_N=D;   end
      10:begin p_wsel=4; p_K=D;   p_N=DFF; end
      12:begin p_wsel=5; p_K=DFF; p_N=D;   end
      //  attention weights = PS re-organized K^T (QKt) and V (SV) of the
      //  current head, from the captured DDR planes; zero beyond m_cur.
      5: begin p_wsel=6; p_K=DH;   p_N=m_cur; end
      6: begin p_wsel=7; p_K=m_cur; p_N=DH;   end
      14:begin p_wsel=8; p_K=D;   p_N=D;    end    // patch embedding
      15:begin p_wsel=9; p_K=D;   p_N=1000; end    // classifier
      default: begin p_wsel=0; p_K=D; p_N=DA; end
    endcase
  end
  function integer wmat_at; input integer wsel, k, n;
    begin
      case (wsel)
        0: wmat_at = $signed(wq[k*DA + n]);   1: wmat_at = $signed(wk[k*DA + n]);
        2: wmat_at = $signed(wv[k*DA + n]);   3: wmat_at = $signed(wo[k*D  + n]);
        4: wmat_at = $signed(w1[k*DFF + n]);
        //  ddr_k/ddr_v beat (cg*M + tok) carries 32 channels, already signed
        //  (the tee flips the zp-128 MSB); channel = head*64 + local.
        6: wmat_at = $signed(ddr_k[(dut.u_main.cur_head*2 + k/32)*M + n][(k%32)*8 +: 8]);  // K^T[k=ch][n=tok]
        7: wmat_at = $signed(ddr_v[(dut.u_main.cur_head*2 + n/32)*M + k][(n%32)*8 +: 8]);  // V[k=tok][n=ch]
        8: wmat_at = $signed(wpe[k*D + n]);
        9: wmat_at = $signed(whead[k*1000 + n]);
        default: wmat_at = $signed(w2[k*D + n]);
      endcase
    end
  endfunction
  task set_ws;
    integer g2, rem, st2, c2, r2, kk2, nn2, i2, sfv, A1v, A2v, w1v, w2v, npl;
    begin
      npl = dut.u_main.e_npass;
      if (npl == 0) npl = 1;
      g2  = ws_idx / (R*BP*C);  rem = ws_idx % (R*BP*C);
      st2 = rem / (C*BP);       c2  = (rem % (C*BP)) / BP;  r2 = rem % BP;
      for (i2 = 0; i2 < BP; i2 = i2 + 1) begin
`ifdef WL_NO_LOOP
        //  weight-stationary array: beat = weight row r2, lane = output pair
        kk2 = (g2 % npl)*R*BP + st2*BP + r2;  nn2 = i2;
`else
        //  weight-loop array: beat = local-RAM word r2, lane = PE row i2
        //  holding output pair (r2 - 2*i2) mod BP -- the host-side
        //  anti-diagonal re-organization (wlcu.v)
  `ifdef WL_OLD_PE
        kk2 = (g2 % npl)*R*BP + st2*BP + i2;  nn2 = (r2 - 2*i2 + 4*BP) % BP;
  `else
        //  default PE: one row per cycle -> anti-diagonal slope 1
        kk2 = (g2 % npl)*R*BP + st2*BP + i2;  nn2 = (r2 - i2 + 4*BP) % BP;
  `endif
`endif
        w1v = (kk2 < p_K && ((g2/npl)*C+c2)*2*BP + 2*nn2   < p_N) ? wmat_at(p_wsel, kk2, ((g2/npl)*C+c2)*2*BP + 2*nn2)   : 0;
        w2v = (kk2 < p_K && ((g2/npl)*C+c2)*2*BP + 2*nn2+1 < p_N) ? wmat_at(p_wsel, kk2, ((g2/npl)*C+c2)*2*BP + 2*nn2+1) : 0;
        if (w2v >= 0) begin sfv=0; A1v= w1v; A2v= w2v; end
        else          begin sfv=1; A1v=-w1v; A2v=-w2v; end
`ifdef REF_EXACT
        ws_a_row[i2*A_W +: A_W] = ((A1v & 255) << 17) | (A2v & 255);   // 8-bit A1 (gap)
`else
        ws_a_row[i2*A_W +: A_W] = ((A1v & 511) << 17) | (A2v & 255);
`endif
        ws_sf_row[i2] = sfv[0];
      end
    end
  endtask
  always @(posedge clk) if (ws_pop) begin ws_idx = ws_idx + 1; set_ws; end
  always @(posedge dut.u_main.e_start) begin ws_idx = 0; set_ws; end
`ifdef WS_GAPS
  //  GAPPED projection-weight stream (DMA-jitter model). The back-pressure
  //  gate in wl_ctrl keeps every pass bit-exact under mid-run stalls; only
  //  the cycle count may change. ~20% single-cycle gaps plus a 40-cycle
  //  stall roughly every 3000 cycles. ws_ok stays tied high in this TB, so
  //  runs start on an unfilled FIFO -- the harsh case.
  integer gseed = 32'h5EED5EED, gstall = 0;
  initial if ($value$plusargs("gseed=%d", gseed)) $display("WS_GAPS seed override = %0d", gseed);
  //  +gapmode=prologue|stream|short|stall confines the injection to one
  //  engine phase or one gap kind.
  reg [8*8-1:0] gapmode = "all";
  initial if (!$value$plusargs("gapmode=%s", gapmode)) gapmode = "all";
  wire gm_pro = (gapmode == "prologue"), gm_str = (gapmode == "stream"),
       gm_sht = (gapmode == "short"),    gm_stl = (gapmode == "stall");
  wire gap_phase_ok = gm_pro ? dut.u_eng.u_ctrl.prologue
                    : gm_str ? !dut.u_eng.u_ctrl.prologue : 1'b1;
  always @(negedge clk) begin
    if ($test$plusargs("nogaps")) ws_valid = 1;        // +nogaps: gaps off
    else if (!gap_phase_ok) begin gstall = 0; ws_valid = 1; end
    else if (gstall > 0) begin gstall = gstall - 1; ws_valid = 0; end
    else if (!gm_sht && $random(gseed) % 3000 == 0) begin gstall = 40; ws_valid = 0; end
    else if (gm_stl) ws_valid = 1;
    else ws_valid = ($random(gseed) % 5 != 0);
  end
`endif

  // ---------------- requant constant provider -----------------------------
  integer pi, pch;
  always @(posedge clk) begin
    for (pi = 0; pi < 2*BP; pi = pi + 1) begin
      pch = dut.u_main.prm_addr*2*BP + pi;
      prm_m0_in  [pi*16 +: 16] <= 16'd0;
      prm_sh_in  [pi*6  +: 6 ] <= 6'd0;
      prm_bias_in[pi*32 +: 32] <= 32'd0;
      case (cur_stage)
        1,2,3: if (pch < DA) begin
          prm_m0_in[pi*16 +: 16] <= (cur_stage==1) ? wq_m0[pch] : (cur_stage==2) ? wk_m0[pch] : wv_m0[pch];
          prm_sh_in[pi*6 +: 6]   <= (cur_stage==1) ? wq_sh[pch] : (cur_stage==2) ? wk_sh[pch] : wv_sh[pch];
          prm_bias_in[pi*32+:32] <= (cur_stage==1) ? wq_bs[pch] : (cur_stage==2) ? wk_bs[pch] : wv_bs[pch];
        end
        6: begin
          prm_m0_in[pi*16+:16] <= lc_ctx_m0[cur_layer];
          prm_sh_in[pi*6+:6]   <= lc_ctx_sh[cur_layer];
          prm_bias_in[pi*32+:32] <= 32'd0;
        end
        7: if (pch < D) begin
          prm_m0_in[pi*16+:16]<=wo_m0[pch]; prm_sh_in[pi*6+:6]<=wo_sh[pch];
          prm_bias_in[pi*32+:32]<=wo_bs[pch];
        end
        10: if (pch < DFF) begin
          prm_m0_in[pi*16+:16]<=w1_m0[pch]; prm_sh_in[pi*6+:6]<=w1_sh[pch];
          prm_bias_in[pi*32+:32]<=w1_bs[pch];
        end
        12: if (pch < D) begin
          prm_m0_in[pi*16+:16]<=w2_m0[pch]; prm_sh_in[pi*6+:6]<=w2_sh[pch];
          prm_bias_in[pi*32+:32]<=w2_bs[pch];
        end
        14: if (pch < D) begin                       // patch embedding
          prm_m0_in[pi*16+:16]<=wpe_m0[pch]; prm_sh_in[pi*6+:6]<=wpe_sh[pch];
          prm_bias_in[pi*32+:32]<=wpe_bs[pch];
        end
        15: if (pch < 1000) begin                    // classifier
          prm_m0_in[pi*16+:16]<=wh_m0[pch]; prm_sh_in[pi*6+:6]<=wh_sh[pch];
          prm_bias_in[pi*32+:32]<=wh_bs[pch];
        end
        default: ;
      endcase
    end
  end

  // ---------------- GELU LUT: u8 content through the {~msb,low7} lookup ---
  task load_gelu_lut;
    integer i;
    begin
      for (i = 0; i < 256; i = i + 1) begin
        @(negedge clk); gl_lut_we = 1; gl_lut_addr = i[7:0];
        //  DUT looks up fzlut[code ^ 0x80]; content is u8-indexed ->
        //  pre-permute so fzlut[u8^0x80] = gelu_tab[u8]
        gl_lut_data = gelu_tab[i[7:0] ^ 8'h80];
      end
      @(negedge clk); gl_lut_we = 0;
    end
  endtask

  // ---------------- readback helpers (u8, UNSIGNED) ------------------------
  function integer h_read; input integer t; input integer ch;
    begin
      //  the LN output lands in FM region A
      h_read = ((ch/32) % 2)
        ? dut.u_buf.buf_a1[t*(DW/2) + ch/64][(ch%32)*8 +: 8]
        : dut.u_buf.buf_a0[t*(DW/2) + ch/64][(ch%32)*8 +: 8];
    end
  endfunction
  function integer x0_read; input integer t; input integer ch;
    begin
      //  the single residual copy inside the LN block
      x0_read = dut.u_lnb.xbuf[t*DW + ch/32][(ch%32)*8 +: 8];
    end
  endfunction
`ifdef STAGE_PROBES
  function integer a_read; input integer t; input integer ch;
    begin
      a_read = ((ch/32) % 2)
        ? dut.u_buf.buf_a1[t*(DW/2) + ch/64][(ch%32)*8 +: 8]
        : dut.u_buf.buf_a0[t*(DW/2) + ch/64][(ch%32)*8 +: 8];
    end
  endfunction
  function integer f_read; input integer t; input integer ch;   // FFN row (3072 ch)
    localparam integer FH = (DFF/LANES)/2;
    begin
      f_read = ((ch/32) % 2)
        ? dut.u_buf.buf_f1[t*FH + ch/64][(ch%32)*8 +: 8]
        : dut.u_buf.buf_f0[t*FH + ch/64][(ch%32)*8 +: 8];
    end
  endfunction
  reg [7:0] pgold [0:M*DFF-1];
  task stage_probe(input integer li, input integer st, input [8*24-1:0] name,
                   input integer which, input [8*8-1:0] gname);
    integer nch, t, ch, e, got;
    begin
      while (!(cur_layer == li && cur_stage == st)) @(posedge clk);
      @(posedge clk);
      nch = (which == 2) ? DFF : D;
      $sformat(fp, "rtl_vec_c/L%02d/%0s.memh", li, gname);
      $readmemh(fp, pgold);
      e = 0;
      for (t = 0; t < M; t = t + 1)
        for (ch = 0; ch < nch; ch = ch + 1) begin
          //  which: 0 = region A, 1 = region B slots 12..23, 2 = B
          got = (which == 0) ? a_read(t, ch) : (which == 1) ? f_read(t, 768 + ch) : f_read(t, ch);
          if (got !== pgold[t*nch + ch]) begin
            e = e + 1;
            if (e < 4) $display("  L%0d %0s MISMATCH tok %0d ch %0d got %0d want %0d",
                                li, name, t, ch, got, pgold[t*nch + ch]);
          end
        end
      $display("[%0t] L%0d PROBE %0s: %0d mismatches %s", $time, li, name, e,
               e ? "FAIL" : "(BIT-EXACT)");
    end
  endtask
`endif

  // ---------------- progress trace -----------------------------------------
  integer cyc = 0;
  reg [3:0] last_layer = 4'hF;
`ifdef STAGE_TRACE
  //  MEASURED stage breakdown (TB only): every clock while busy, count the
  //  cycle into bin {phase, cur_stage} and, if the MatMul array is running
  //  (dut.e_busy), into the engine-busy bin too. Entries count stage visits.
  integer tr_tot [0:47];  integer tr_eng [0:47];  integer tr_ent [0:47];
  integer tr_i;  reg [5:0] tr_prev = 6'h3F;
  initial for (tr_i = 0; tr_i < 48; tr_i = tr_i + 1) begin
    tr_tot[tr_i] = 0; tr_eng[tr_i] = 0; tr_ent[tr_i] = 0;
  end
  always @(posedge clk) if (busy) begin : TRB
    integer b; b = phase * 16 + cur_stage;
    tr_tot[b] = tr_tot[b] + 1;
    if (dut.e_busy) tr_eng[b] = tr_eng[b] + 1;
    if ({phase, cur_stage} != tr_prev) begin tr_ent[b] = tr_ent[b] + 1; tr_prev = {phase, cur_stage}; end
  end
  task print_trace;
    integer b, te, tt;
    reg [8*8-1:0] nm;
    begin
      te = 0; tt = 0;
      $display("=== STAGE TRACE (cycles while busy; eng = MatMul array busy) ===");
      for (b = 0; b < 48; b = b + 1) if (tr_tot[b] > 0) begin
        case (b % 16)
          0: nm = "LN1"; 1: nm = "Q"; 2: nm = "K"; 3: nm = "V"; 4: nm = "CAPW";
          5: nm = "QKt"; 6: nm = "SV"; 7: nm = "Wo"; 8: nm = "RES1"; 9: nm = "LN2";
          10: nm = "FC1"; 11: nm = "GELU"; 12: nm = "FC2"; 13: nm = "RES2";
          14: nm = "PE"; default: nm = "HEAD";
        endcase
        $display("TRACE phase %0d stage %2d %-6s visits %4d  total %8d  eng_busy %8d  eng_idle %8d",
                 b / 16, b % 16, nm, tr_ent[b], tr_tot[b], tr_eng[b], tr_tot[b] - tr_eng[b]);
        te = te + tr_eng[b]; tt = tt + tr_tot[b];
      end
      $display("TRACE SUM total %0d  eng_busy %0d  eng_idle %0d", tt, te, tt - te);
    end
  endtask
`endif
  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (busy && (cur_layer !== last_layer)) begin
      $display("[%9d] === LAYER %0d begins ===", cyc, cur_layer);
      last_layer <= cur_layer;
    end
  end

  // ---------------- front / back checks (concurrent) ------------------------
  function integer fa_read; input integer t; input integer ch;   // region A
    begin
      fa_read = ((ch/32) % 2)
        ? dut.u_buf.buf_a1[t*(DW/2) + ch/64][(ch%32)*8 +: 8]
        : dut.u_buf.buf_a0[t*(DW/2) + ch/64][(ch%32)*8 +: 8];
    end
  endfunction
  function integer fb_read; input integer t; input integer ch;   // region B
    localparam integer FHB = (DFF/LANES)/2;
    begin
      fb_read = ((ch/32) % 2)
        ? dut.u_buf.buf_f1[t*FHB + ch/64][(ch%32)*8 +: 8]
        : dut.u_buf.buf_f0[t*FHB + ch/64][(ch%32)*8 +: 8];
    end
  endfunction
  integer lerr_front = 0, lerr_back = 0;
  integer fe, ft, fch, best, bi;
  initial begin
    @(posedge rst_n);
    @(posedge start);
    if (run_front) begin
      //  embeddings (B slots 0..11, row 0 = CLS) at the front residual's entry
      while (!(phase == 2'd0 && cur_stage == 4'd8)) @(posedge clk);
      repeat (4) @(posedge clk);
      fe = 0;
      for (ft = 0; ft < M; ft = ft + 1)
        for (fch = 0; fch < D; fch = fch + 1)
          if (fb_read(ft, fch) !== f_embed[ft*D + fch]) begin
            if (fe < 4) $display("  PE MISMATCH tok %0d ch %0d got %0d want %0d",
                                 ft, fch, fb_read(ft, fch), f_embed[ft*D + fch]);
            fe = fe + 1;
          end
      $display("[%9d] FRONT patch embedding: %0d mismatches %s", cyc, fe, fe ? "FAIL" : "(BIT-EXACT)");
      if (fe) lerr_front = fe;
      //  layer-0 input (residual x) once the front residual retired
      while (phase != 2'd1) @(posedge clk);
      fe = 0;
      for (ft = 0; ft < M; ft = ft + 1)
        for (fch = 0; fch < D; fch = fch + 1)
          if (x0_read(ft, fch) !== g_x[ft*D + fch]) begin
            if (fe < 4) $display("  X0 MISMATCH tok %0d ch %0d got %0d want %0d",
                                 ft, fch, x0_read(ft, fch), g_x[ft*D + fch]);
            fe = fe + 1;
          end
      $display("[%9d] FRONT residual (layer-0 input): %0d mismatches %s", cyc, fe, fe ? "FAIL" : "(BIT-EXACT)");
      if (fe) lerr_front = lerr_front + fe;
    end
    if (run_back) begin
      //  final LayerNorm output (region A) at the classifier's entry
      while (cur_stage !== 4'd15) @(posedge clk);
      fe = 0;
      for (ft = 0; ft < M; ft = ft + 1)
        for (fch = 0; fch < D; fch = fch + 1)
          if (fa_read(ft, fch) !== lnf_gold[ft*D + fch]) begin
            if (fe < 4) $display("  LNF MISMATCH tok %0d ch %0d got %0d want %0d",
                                 ft, fch, fa_read(ft, fch), lnf_gold[ft*D + fch]);
            fe = fe + 1;
          end
      $display("[%9d] BACK final LayerNorm: %0d mismatches %s", cyc, fe, fe ? "FAIL" : "(BIT-EXACT)");
      lerr_back = fe;
      //  logits: token 0 of the classifier output (region B, 1000 classes)
      while (!done) @(posedge clk);
      repeat (4) @(posedge clk);
      fe = 0; best = -1; bi = 0;
      for (fch = 0; fch < 1000; fch = fch + 1) begin
        if (fb_read(0, fch) !== logits_gold[fch]) begin
          if (fe < 4) $display("  LOGIT MISMATCH class %0d got %0d want %0d",
                               fch, fb_read(0, fch), logits_gold[fch]);
          fe = fe + 1;
        end
        if (fb_read(0, fch) > best) begin best = fb_read(0, fch); bi = fch; end
      end
      $display("[%9d] BACK classifier logits: %0d mismatches %s -- predicted class %0d",
               cyc, fe, fe ? "FAIL" : "(BIT-EXACT)", bi);
      lerr_back = lerr_back + fe;
    end
  end

  // ---------------- run -----------------------------------------------------
  integer i, t, sub, lane, li, e_l1, e_y, start_cyc;
  integer lerr [0:NL-1];
  initial begin
    if (LS == 0) $readmemh("rtl_vec_c/g_x.memh", g_x);
    else begin
      $sformat(fp, "rtl_vec_c/L%02d/y_gold.memh", LS - 1); $readmemh(fp, g_x);
      $display("=== TAIL RUN: layers %0d..%0d, input = L%02d y_gold ===", LS, NL-1, LS-1);
    end
    $readmemh("rtl_vec_c/lcon_ln1_m0.memh",  lc_ln1_m0);
    $readmemh("rtl_vec_c/lcon_ln1_sh.memh",  lc_ln1_sh);
    $readmemh("rtl_vec_c/lcon_ln1_zp.memh",  lc_ln1_zp);
    $readmemh("rtl_vec_c/lcon_ln1_zpin.memh",lc_ln1_zpin);
    $readmemh("rtl_vec_c/lcon_ln2_m0.memh",  lc_ln2_m0);
    $readmemh("rtl_vec_c/lcon_ln2_sh.memh",  lc_ln2_sh);
    $readmemh("rtl_vec_c/lcon_ln2_zp.memh",  lc_ln2_zp);
    $readmemh("rtl_vec_c/lcon_ln2_zpin.memh",lc_ln2_zpin);
    $readmemh("rtl_vec_c/lcon_sx_m0.memh",   lc_sx_m0);
    $readmemh("rtl_vec_c/lcon_sx_sh.memh",   lc_sx_sh);
    $readmemh("rtl_vec_c/lcon_sx_zp.memh",   lc_sx_zp);
    $readmemh("rtl_vec_c/lcon_cz_lo.memh",   lc_cz_lo);
    $readmemh("rtl_vec_c/lcon_cz_hi.memh",   lc_cz_hi);
    $readmemh("rtl_vec_c/lcon_ctx_m0.memh",  lc_ctx_m0);
    $readmemh("rtl_vec_c/lcon_ctx_sh.memh",  lc_ctx_sh);
    $readmemh("rtl_vec_c/lcon_ctx_zp.memh",  lc_ctx_zp);
    $readmemh("rtl_vec_c/lcon_zp_qkv_out.memh", lc_zqkv);
    $readmemh("rtl_vec_c/lcon_zp_wo_out.memh",  lc_zwo);
    $readmemh("rtl_vec_c/lcon_zp_fc2_out.memh", lc_zfc2);
    $readmemh("rtl_vec_c/lcon_r1_m0a.memh", lc_r1_m0a);
    $readmemh("rtl_vec_c/lcon_r1_m0b.memh", lc_r1_m0b);
    $readmemh("rtl_vec_c/lcon_r1_ts.memh",  lc_r1_ts);
    $readmemh("rtl_vec_c/lcon_r1_zpo.memh", lc_r1_zpo);
    $readmemh("rtl_vec_c/lcon_r1_zpy.memh", lc_r1_zpy);
    $readmemh("rtl_vec_c/lcon_r1_zpn.memh", lc_r1_zpn);
    $readmemh("rtl_vec_c/lcon_r2_m0a.memh", lc_r2_m0a);
    $readmemh("rtl_vec_c/lcon_r2_m0b.memh", lc_r2_m0b);
    $readmemh("rtl_vec_c/lcon_r2_ts.memh",  lc_r2_ts);
    $readmemh("rtl_vec_c/lcon_r2_zpo.memh", lc_r2_zpo);
    $readmemh("rtl_vec_c/lcon_r2_zpy.memh", lc_r2_zpy);
    $readmemh("rtl_vec_c/lcon_r2_zpn.memh", lc_r2_zpn);
    load_layer(LS);
    if (g_x[0] === 8'hxx || wq[0] === 8'hxx || lc_ln1_m0[0] === 16'hxxxx) begin
      $display("FATAL: rtl_vec_c did not load"); $fatal(1);
    end

    repeat (4) @(posedge clk); rst_n = 1; @(posedge clk);
    load_gelu_lut;
    run_front = $test$plusargs("front");
    run_back  = $test$plusargs("back");
    if (run_front || run_back) load_front_back;
    //  residual x: the layer-0 input or, with +front, the position-embedding
    //  codes the front residual adds the embeddings to
    for (t = 0; t < M; t = t + 1)
      for (sub = 0; sub < DW; sub = sub + 1) begin
        @(negedge clk);
`ifdef LN16
        //  LN16 applies 1 beat per 2 cycles: drive the host LN load at the wl_system rate
        //  (CC_GX: ld_en only on gx_half = 1 row per 2 cycles); 1/cycle overruns the ring.
        if (!run_front) begin ld_en = 0; @(negedge clk); end
`endif
        ld_en = 1; ld_dst = 2'd0; ld_tok = t[8:0]; ld_sub = sub[5:0];
        for (lane = 0; lane < LANES; lane = lane + 1)
          ld_row[lane*8 +: 8] = run_front ? f_pos[t*D + sub*LANES + lane]
                                          : g_x[t*D + sub*LANES + lane];
      end
    if (run_front) begin
      //  image pixels (u8, row 0 dummy) -> FM region A; CLS embedding -> B row 0
      for (t = 0; t < M; t = t + 1)
        for (sub = 0; sub < DW; sub = sub + 1) begin
          @(negedge clk);
          ld_en = 1; ld_dst = 2'd1; ld_tok = t[8:0]; ld_sub = sub[5:0];
          for (lane = 0; lane < LANES; lane = lane + 1)
            ld_row[lane*8 +: 8] = f_pix[t*D + sub*LANES + lane];
        end
      for (sub = 0; sub < DW; sub = sub + 1) begin
        @(negedge clk);
        ld_en = 1; ld_dst = 2'd2; ld_tok = 9'd0; ld_sub = sub[5:0];
        for (lane = 0; lane < LANES; lane = lane + 1)
          ld_row[lane*8 +: 8] = f_embed[sub*LANES + lane];
      end
    end
    @(negedge clk); ld_en = 0; ld_dst = 2'd0;
    $display("=== C vectors + LUT loaded, starting 12-layer chain ===");
    start_cyc = cyc;
    @(negedge clk); start = 1; @(negedge clk); start = 0;

    for (li = LS; li < LE; li = li + 1) begin
      // ---- LN1 check ----
      while (!(cur_layer == li && cur_stage == 2)) @(posedge clk);
      @(posedge clk);
      $sformat(fp, "rtl_vec_c/L%02d/ln1_gold.memh", li);
      $readmemh(fp, l1gold);
      e_l1 = 0;
      for (t = 0; t < M; t = t + 1)
        for (lane = 0; lane < D; lane = lane + 1)
          if (h_read(t, lane) !== l1gold[t*D + lane]) begin
            e_l1 = e_l1 + 1;
            if (e_l1 < 4) $display("  L%0d LN1 MISMATCH tok %0d ch %0d got %0d want %0d",
              li, t, lane, h_read(t, lane), l1gold[t*D + lane]);
          end
      $display("[%9d] L%0d LN1: %0d mismatches %s", cyc, li, e_l1,
               e_l1 ? "FAIL" : "(BIT-EXACT)");
`ifdef STAGE_PROBES
      //  per-stage localisation: check each GEMM's landing buffer at the
      //  entry of the stage that follows it.
`ifdef DUMP_QKV
      //  self-reference dump of Q (buf_a), K (buf_f ch 0..767) and V (buf_f ch
      //  1536..2303) at the first QKt of the layer, for a gapped-vs-gapless diff
      begin : DQKV
        integer fd, t, ch; reg [8*32-1:0] fn;
        while (!(cur_layer == li && cur_stage == 5)) @(posedge clk);
        repeat (4) @(posedge clk);
        $sformat(fn, "qkv_L%02d.txt", li); fd = $fopen(fn, "w");
        for (t = 0; t < M; t = t + 1) begin
          for (ch = 0; ch < D; ch = ch + 1) $fwrite(fd, "Q %0d %0d %0d\n", t, ch, f_read(t, 768 + ch));
          for (ch = 0; ch < D; ch = ch + 1) $fwrite(fd, "K %0d %0d %0d\n", t, ch, f_read(t, ch));
          for (ch = 0; ch < D; ch = ch + 1) $fwrite(fd, "V %0d %0d %0d\n", t, ch, f_read(t, 1536 + ch));
        end
        $fclose(fd); $display("[%0t] L%0d QKV dumped", $time, li);
      end
`endif
      //  LAYER 0 ONLY: rtl_vec_c has ctx/ao/h1g/fc2 goldens for L00 alone;
      //  $readmemh on a missing file keeps the previous contents (a WARNING,
      //  not an error), so the check of another layer would compare against
      //  layer 0's data. The authoritative per-layer check is the Y compare
      //  below.
      if (li == 0) begin
      stage_probe(li, 7,  "ctx (SV out, buf_a)",   0, "ctx_gold");   // ST_WO entry
      stage_probe(li, 8,  "ao  (Wo out, B 12..23)", 1, "ao_gold");   // ST_RES1 entry
      stage_probe(li, 12, "h1g (FC1+GELU, buf_f)", 2, "h1g_gold");   // ST_FC2 entry
      stage_probe(li, 13, "fc2 (FC2 out, A)",      0, "fc2_gold");   // ST_RES2 entry
      end
`endif

      // ---- next layer's LN1 constants are loaded at RES2 entry ----
      if (li < 11) begin
        while (!(cur_layer == li && cur_stage == 13)) @(posedge clk);
        $sformat(fp, "rtl_vec_c/L%02d/ln1_g.memh", li+1); $readmemh(fp, ln1n_g);
        $sformat(fp, "rtl_vec_c/L%02d/ln1_b.memh", li+1); $readmemh(fp, ln1n_b);
        $sformat(fp, "rtl_vec_c/L%02d/ln1_a.memh", li+1); $readmemh(fp, ln1n_a);
        //  The apply of the RES2 stream drains INTO layer li+1 (the next QKV consumes LN1 rows as
        //  ready[t] rises), so when cur_layer flips the view falls back to ln1_* for the cycle(s)
        //  before load_layer(li+1) reloads them. ln1_* of layer li is no longer read after RES2
        //  entry, so the next set is loaded into BOTH arrays here (the hardware bank holds one set,
        //  host-written during layer li).
        $sformat(fp, "rtl_vec_c/L%02d/ln1_g.memh", li+1); $readmemh(fp, ln1_g);
        $sformat(fp, "rtl_vec_c/L%02d/ln1_b.memh", li+1); $readmemh(fp, ln1_b);
        $sformat(fp, "rtl_vec_c/L%02d/ln1_a.memh", li+1); $readmemh(fp, ln1_a);
      end
      // ---- layer output Y ----
      if (li < LE-1) begin
        while (cur_layer != li + 1) @(posedge clk);
        load_layer(li + 1);
        load_gelu_lut;
      end else
        while (!done) @(posedge clk);
      while (dut.u_cop.res_busy) @(posedge clk);
      repeat (14) @(posedge clk);
      $sformat(fp, "rtl_vec_c/L%02d/y_gold.memh", li);
      $readmemh(fp, ygold);
      e_y = 0;
      for (t = 0; t < M; t = t + 1)
        for (lane = 0; lane < D; lane = lane + 1)
          if (x0_read(t, lane) !== ygold[t*D + lane]) begin
            e_y = e_y + 1;
            if (e_y < 4) $display("  L%0d Y MISMATCH tok %0d ch %0d got %0d want %0d",
              li, t, lane, x0_read(t, lane), ygold[t*D + lane]);
          end
      lerr[li] = e_y;
      $display("[%9d] === L%0d Y: %0d mismatches %s ===", cyc, li,
               e_y, e_y ? "FAIL" : "(BIT-EXACT)");
    end

    $display("=== 12-LAYER C-CHAIN VERDICT ===");
    for (li = LS; li < LE; li = li + 1)
      $display("   L%02d: %s (%0d)", li, lerr[li] ? "FAIL" : "PASS", lerr[li]);
    if (run_front || run_back) begin
      repeat (8) @(posedge clk);                     // let the back checks print
      if (run_front) $display("   FRONT (patch embed + residual): %s (%0d)",
                              lerr_front ? "FAIL" : "PASS", lerr_front);
      if (run_back)  $display("   BACK (final LN + classifier): %s (%0d)",
                              lerr_back ? "FAIL" : "PASS", lerr_back);
    end
`ifdef STAGE_TRACE
    print_trace;
`endif
    $display("TOTAL CYCLES (start->done): %0d  =>  %.3f ms @300 MHz",
             cyc - start_cyc, (cyc - start_cyc) / 300000.0);
    $finish;
  end
endmodule
