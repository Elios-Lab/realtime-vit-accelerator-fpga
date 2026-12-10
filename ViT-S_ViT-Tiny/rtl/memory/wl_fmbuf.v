// ============================================================================
//  wl_fmbuf.v -- the single on-chip FM buffer (reference design, Sec. VI):
//  K/V are written to the DRAM, all other data is stored here. TWO regions
//  whose lifetimes are shared by stage:
//
//    A  197 x  768  (24 groups / token, 12 slots per bank)
//    B  197 x 3072  (96 groups / token, 48 slots per bank)
//
//  Stage map (slot = 32-channel group pair index within a bank; every stage
//  reads one region and writes the other, or uses distinct ports):
//    LN1   x (LN block)        -> A
//    K     A                   -> B slots  0..11     (captured to DRAM)
//    V     A                   -> B slots 24..35     (CAP(K) reads B: 1R+1W)
//    CAPW  B (K/V capture)
//    Q     A                   -> B slots 12..23
//    QKt   B (Q, slot 12+h)    -> softmax score buffer
//    SMX                       -> B slots  0..3      (probs; K region dead)
//    SV    B (probs)           -> A slot h           (ctx; LN1 out dead)
//    Wo    A (ctx)             -> B slots 12..23     (Q dead)
//    RES1  addend B 12..23 (+ x in the LN block)
//    LN2   x                   -> A                  (ctx dead)
//    FC1   A                   -> B slots  0..47     (GELU fused)
//    FC2   B                   -> A
//    RES2  addend A
//  Peak live data = A + B = 6.05 Mb (FC1/FC2: LN2 out + hidden, hidden +
//  FC2 out); plus the residual x, 1.21 Mb, held in the LN block.
//
//  Ports per bank: one write (engine | LN | GELU | probs, never concurrent)
//  and one read (FM | capture | GELU | RES addend, never concurrent).
//  src/dst encoding (wl_seq_route): 1 = A, 2 = B, others = none.
//  Region offsets are applied OUTSIDE (fm_kblk / o_block_f already carry
//  them) except the RES addend's B offset (RB_RES1 below).
// ============================================================================
`include "vit_wl_params.vh"

module wl_fmbuf #(
  parameter BP    = `WL_B,
  parameter R     = `WL_R,
  parameter MTOK  = `VIT_TOKENS,
  parameter D     = `VIT_D,
  parameter DFF   = `VIT_DFF,
  parameter LANES = 32,
  parameter FMW   = R*BP
)(
  input  wire clk,
  // ---- engine FM read ----
  input  wire fm_req,
  input  wire [7:0]  fm_row,
  input  wire [5:0]  fm_kblk,
  input  wire [7:0]  row_base,
  input  wire [1:0]  src_sel,            // 1 = A, 2 = B
  output wire [FMW*8-1:0] fm_slice,
  // ---- engine output write, two banks ----
  input  wire [1:0]          o_valid,
  input  wire [2*8-1:0]      o_mrow_f,
  input  wire [2*6-1:0]      o_block_f,
  input  wire [2*LANES*8-1:0] o_row_f,
  input  wire [1:0]  dst_sel,            // 1 = A, 2 = B
  //  patch-embedding GEMM must not overwrite token row 0 (the CLS
  //  embedding the host loaded into B row 0)
  input  wire skip_row0,
  //  host load into the FM buffer (image pixels -> A, CLS row -> B)
  input  wire hl_en,
  input  wire hl_b,               // 0 = A, 1 = B
  input  wire [8:0]  hl_tok,
  input  wire [5:0]  hl_sub,             // 32-lane group (bank = sub[0])
  input  wire [LANES*8-1:0] hl_row,
  // ---- LayerNorm output -> A ----
  input  wire ln_wr_en,
  input  wire [8:0]  ln_wr_tok,
  input  wire [5:0]  ln_wr_sub,
  input  wire [LANES*8-1:0] ln_wr_row,
  // ---- unfused GELU path on B (kept for completeness) ----
  input  wire gl_rd_en,
  input  wire [19:0] gl_rd_idx,
  output reg  [LANES*8-1:0] gl_rd_row,
  input  wire gl_wr_en,
  input  wire [19:0] gl_wr_idx,
  input  wire [LANES*8-1:0] gl_wr_row,
  // ---- residual addend read (RES1: Wo out in B; RES2: FC2 out in A) ----
  input  wire rs_rd_en,
  input  wire rs_src_a,           // 1 = A (RES2), 0 = B (RES1)
  input  wire rs_b_low,           // front RES: B slots 0..11 (embeddings)
  input  wire [8:0]  rs_rd_tok,
  input  wire [5:0]  rs_rd_sub,
  output wire [LANES*8-1:0] res_add_row,
  // ---- K/V capture read (B) ----
  input  wire cp_rd_en,
  input  wire cp_rd_isv,
  input  wire [8:0]  cp_rd_tok,
  input  wire [4:0]  cp_rd_cg,
  output wire [LANES*8-1:0] cp_rd_row,
  // ---- softmax probabilities -> B ----
  input  wire pw_en,
  input  wire pw_bank,
  input  wire [19:0] pw_addr,
  input  wire [LANES*8-1:0] pw_data
);
  // ---- ONE register stage on every input. The path sequencer state ->
  //  enable/address decode -> block-RAM enables of this buffer (258 RAMB36
  //  spread over the die) is long and routing-dominated; UG949 'Performance
  //  Considerations When Implementing RAM' asks for registered address/control
  //  inputs on large arrays. Reads AND writes are delayed by the same cycle, so
  //  their relative order inside the buffer is unchanged. Every output
  //  (fm_slice, gl_rd_row, cp_rd_row, res_add_row) includes this cycle, and the
  //  consumers in wl_accel_core / wl_ctrl (FM_LAT 3) account for it.
  reg fm_req_q;
  reg [7:0] fm_row_q;
  reg [5:0] fm_kblk_q;
  reg [7:0] row_base_q;
  reg [1:0] src_sel_q;
  reg [1:0] o_valid_q;
  reg [2*8-1:0] o_mrow_f_q;
  reg [2*6-1:0] o_block_f_q;
  reg [2*LANES*8-1:0] o_row_f_q;
  reg [1:0] dst_sel_q;
  reg skip_row0_q;
  reg hl_en_q;
  reg hl_b_q;
  reg [8:0] hl_tok_q;
  reg [5:0] hl_sub_q;
  reg [LANES*8-1:0] hl_row_q;
  reg ln_wr_en_q;
  reg [8:0] ln_wr_tok_q;
  reg [5:0] ln_wr_sub_q;
  reg [LANES*8-1:0] ln_wr_row_q;
  reg gl_rd_en_q;
  reg [19:0] gl_rd_idx_q;
  reg gl_wr_en_q;
  reg [19:0] gl_wr_idx_q;
  reg [LANES*8-1:0] gl_wr_row_q;
  reg rs_rd_en_q;
  reg rs_src_a_q;
  reg rs_b_low_q;
  reg [8:0] rs_rd_tok_q;
  reg [5:0] rs_rd_sub_q;
  reg cp_rd_en_q;
  reg cp_rd_isv_q;
  reg [8:0] cp_rd_tok_q;
  reg [4:0] cp_rd_cg_q;
  reg pw_en_q;
  reg pw_bank_q;
  reg [19:0] pw_addr_q;
  reg [LANES*8-1:0] pw_data_q;   // registered with pw_en / pw_addr: each probability
  //  row is stored under its own address.
  always @(posedge clk) begin
    fm_req_q <= fm_req;
    fm_row_q <= fm_row;
    fm_kblk_q <= fm_kblk;
    row_base_q <= row_base;
    src_sel_q <= src_sel;
    o_valid_q <= o_valid;
    o_mrow_f_q <= o_mrow_f;
    o_block_f_q <= o_block_f;
    o_row_f_q <= o_row_f;
    dst_sel_q <= dst_sel;
    skip_row0_q <= skip_row0;
    hl_en_q <= hl_en;
    hl_b_q <= hl_b;
    hl_tok_q <= hl_tok;
    hl_sub_q <= hl_sub;
    hl_row_q <= hl_row;
    ln_wr_en_q <= ln_wr_en;
    ln_wr_tok_q <= ln_wr_tok;
    ln_wr_sub_q <= ln_wr_sub;
    ln_wr_row_q <= ln_wr_row;
    gl_rd_en_q <= gl_rd_en;
    gl_rd_idx_q <= gl_rd_idx;
    gl_wr_en_q <= gl_wr_en;
    gl_wr_idx_q <= gl_wr_idx;
    gl_wr_row_q <= gl_wr_row;
    rs_rd_en_q <= rs_rd_en;
    rs_src_a_q <= rs_src_a;
    rs_b_low_q <= rs_b_low;
    rs_rd_tok_q <= rs_rd_tok;
    rs_rd_sub_q <= rs_rd_sub;
    cp_rd_en_q <= cp_rd_en;
    cp_rd_isv_q <= cp_rd_isv;
    cp_rd_tok_q <= cp_rd_tok;
    cp_rd_cg_q <= cp_rd_cg;
    pw_en_q <= pw_en;
    pw_bank_q <= pw_bank;
    pw_addr_q <= pw_addr;
    pw_data_q <= pw_data;
  end

  localparam integer DW  = D / LANES;          // 24 groups per D row
  localparam integer FW  = DFF / LANES;        // 96 groups per FFN row
  localparam integer AH  = DW / 2;             // 12 slots per bank in A
  localparam integer FH  = FW / 2;             // 48 slots per bank in B
  localparam integer RB_RES1 = AH;             // Wo out lives at B slots 12..23

  (* ram_style = "block" *) reg [LANES*8-1:0] buf_a0 [0:MTOK*AH-1];
  (* ram_style = "block" *) reg [LANES*8-1:0] buf_a1 [0:MTOK*AH-1];
  (* ram_style = "block" *) reg [LANES*8-1:0] buf_f0 [0:MTOK*FH-1];
  (* ram_style = "block" *) reg [LANES*8-1:0] buf_f1 [0:MTOK*FH-1];

  // ---- shared address arithmetic ----
  wire [8:0]  fm_g  = row_base_q + fm_row_q;
  wire [8:0]  o_g0  = row_base_q + o_mrow_f_q[0*8 +: 8];
  wire [8:0]  o_g1  = row_base_q + o_mrow_f_q[1*8 +: 8];
  wire [5:0]  o_b0  = o_block_f_q[0*6 +: 6];
  wire [5:0]  o_b1  = o_block_f_q[1*6 +: 6];
  wire [LANES*8-1:0] o_r0 = o_row_f_q[0 +: LANES*8];
  wire [LANES*8-1:0] o_r1 = o_row_f_q[LANES*8 +: LANES*8];

  // ================= region A ===========================================
  wire        o_ok0 = !(skip_row0_q && o_g0 == 9'd0);
  wire        o_ok1 = !(skip_row0_q && o_g1 == 9'd0);
  wire        hla   = hl_en_q && !hl_b_q;
  wire        hlb   = hl_en_q &&  hl_b_q;
  wire        a_we0 = (o_valid_q[0] && o_ok0 && dst_sel_q == 2'd1) || (ln_wr_en_q && !ln_wr_sub_q[0])
                    || (hla && !hl_sub_q[0]);
  wire        a_we1 = (o_valid_q[1] && o_ok1 && dst_sel_q == 2'd1) || (ln_wr_en_q &&  ln_wr_sub_q[0])
                    || (hla &&  hl_sub_q[0]);
  wire [19:0] a_wa0 = hla ? (hl_tok_q*AH + hl_sub_q[5:1]) :
                      ln_wr_en_q ? (ln_wr_tok_q*AH + ln_wr_sub_q[5:1]) : (o_g0*AH + o_b0);
  wire [19:0] a_wa1 = hla ? (hl_tok_q*AH + hl_sub_q[5:1]) :
                      ln_wr_en_q ? (ln_wr_tok_q*AH + ln_wr_sub_q[5:1]) : (o_g1*AH + o_b1);
  wire [LANES*8-1:0] a_wd0 = hla ? hl_row_q : ln_wr_en_q ? ln_wr_row_q : o_r0;
  wire [LANES*8-1:0] a_wd1 = hla ? hl_row_q : ln_wr_en_q ? ln_wr_row_q : o_r1;
  wire        a_rs  = rs_rd_en_q && rs_src_a_q;
  wire        a_re  = fm_req_q | a_rs;
  wire [19:0] a_ra  = a_rs ? (rs_rd_tok_q*AH + rs_rd_sub_q[5:1]) : (fm_g*AH + fm_kblk_q);
  reg [LANES*8-1:0] a_q0, a_q1;
  always @(posedge clk) begin
    if (a_we0) buf_a0[a_wa0] <= a_wd0;
    if (a_re)  a_q0 <= buf_a0[a_ra];
  end
  always @(posedge clk) begin
    if (a_we1) buf_a1[a_wa1] <= a_wd1;
    if (a_re)  a_q1 <= buf_a1[a_ra];
  end

  // ================= region B ===========================================
  wire        f_we0 = (o_valid_q[0] && o_ok0 && dst_sel_q == 2'd2) || (gl_wr_en_q && !gl_wr_idx_q[0])
                    || (pw_en_q && !pw_bank_q) || (hlb && !hl_sub_q[0]);
  wire        f_we1 = (o_valid_q[1] && o_ok1 && dst_sel_q == 2'd2) || (gl_wr_en_q &&  gl_wr_idx_q[0])
                    || (pw_en_q &&  pw_bank_q) || (hlb &&  hl_sub_q[0]);
  wire [19:0] f_wa0 = hlb ? (hl_tok_q*FH + hl_sub_q[5:1]) : pw_en_q ? pw_addr_q :
                      gl_wr_en_q ? gl_wr_idx_q[19:1] : (o_g0*FH + o_b0);
  wire [19:0] f_wa1 = hlb ? (hl_tok_q*FH + hl_sub_q[5:1]) : pw_en_q ? pw_addr_q :
                      gl_wr_en_q ? gl_wr_idx_q[19:1] : (o_g1*FH + o_b1);
  wire [LANES*8-1:0] f_wd0 = hlb ? hl_row_q : pw_en_q ? pw_data_q : gl_wr_en_q ? gl_wr_row_q : o_r0;
  wire [LANES*8-1:0] f_wd1 = hlb ? hl_row_q : pw_en_q ? pw_data_q : gl_wr_en_q ? gl_wr_row_q : o_r1;
  //  CAP mirrors the engine's landing map: group cg at bank cg%2, slot
  //  (V ? DW : 0) + cg/2 (V offset is a SLOT offset, after the bank split)
  wire        f_rs  = rs_rd_en_q && !rs_src_a_q;
  wire [19:0] f_ra  = cp_rd_en_q ? (cp_rd_tok_q*FH + (cp_rd_isv_q ? DW[5:0] : 6'd0)
                                  + cp_rd_cg_q[4:1])
                    : gl_rd_en_q ? gl_rd_idx_q[19:1]
                    : f_rs     ? (rs_rd_tok_q*FH + (rs_b_low_q ? 6'd0 : RB_RES1[5:0])
                                    + rs_rd_sub_q[5:1])
                               : (fm_g*FH + fm_kblk_q);
  wire        f_re  = gl_rd_en_q | fm_req_q | cp_rd_en_q | f_rs;
  reg [LANES*8-1:0] f_q0, f_q1;
  always @(posedge clk) begin
    if (f_we0) buf_f0[f_wa0] <= f_wd0;
    if (f_re)  f_q0 <= buf_f0[f_ra];
  end
  always @(posedge clk) begin
    if (f_we1) buf_f1[f_wa1] <= f_wd1;
    if (f_re)  f_q1 <= buf_f1[f_ra];
  end

  // ---- per-consumer bank selects, delayed to the registered read data ----
  reg gl_bk_q, cp_bk_q, rs_bk_q, rs_a_q;
  always @(posedge clk) begin
    if (gl_rd_en_q) gl_bk_q <= gl_rd_idx_q[0];
    if (cp_rd_en_q) cp_bk_q <= cp_rd_cg_q[0];
    if (rs_rd_en_q) begin rs_bk_q <= rs_rd_sub_q[0]; rs_a_q <= rs_src_a_q; end
  end
  always @* gl_rd_row = gl_bk_q ? f_q1 : f_q0;
  assign cp_rd_row   = cp_bk_q ? f_q1 : f_q0;
  assign res_add_row = rs_a_q ? (rs_bk_q ? a_q1 : a_q0)
                              : (rs_bk_q ? f_q1 : f_q0);

  // ---- FM slice (registered reads) ----
  reg [1:0] src_q;
  always @(posedge clk) if (fm_req_q) src_q <= src_sel_q;
  assign fm_slice = (src_q == 2'd1) ? {a_q1, a_q0} :
                    (src_q == 2'd2) ? {f_q1, f_q0} : {FMW*8{1'b0}};

`ifndef SYNTHESIS
  always @(posedge clk) begin
    if (fm_req_q && (cp_rd_en_q || gl_rd_en_q || rs_rd_en_q) && src_sel_q == 2'd2 &&
        (cp_rd_en_q || gl_rd_en_q || !rs_src_a_q))
      $display("ERROR wl_fmbuf: two readers on region B (t=%0t)", $time);
    if (fm_req_q && a_rs && src_sel_q == 2'd1)
      $display("ERROR wl_fmbuf: two readers on region A (t=%0t)", $time);
    if ((o_valid_q != 0) && dst_sel_q == 2'd1 && ln_wr_en_q)
      $display("ERROR wl_fmbuf: engine and LN write region A together (t=%0t)", $time);
    if ((o_valid_q != 0) && dst_sel_q == 2'd2 && (pw_en_q || gl_wr_en_q))
      $display("ERROR wl_fmbuf: two writers on region B (t=%0t)", $time);
  end
`endif
endmodule
