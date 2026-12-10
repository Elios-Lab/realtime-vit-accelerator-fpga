// ============================================================================
//  tb_system.v -- system-level test bench: the protocol of the host
//  application in Verilog, driving wl_system (C=2) from the memory image
//  file produced by host/build_image.py. The PS model re-organizes the
//  captured K/V planes into attention weight rows.
//
//  Every blob, lcon word and projection-weight row is taken from the image,
//  so a PASS covers the image bytes and the sequence of the application
//  (same sections, same order, same pacing).
//  The K^T / V attention rows are built here from the kvo capture planes
//  (gen_run). This is the reference for the C code of the host application
//  (main.c): same loop, same indices.
//  The sizes come from the VIT_* defines (VIT_SMALL / VIT_TINY); a K/V plane
//  holds DA/32 x M beats.
//
//  Host sequence (one inference, front+back mode):
//    boot : lcon words (CSR 0x0C), mode CSR 0x1C = 3, GELU, layer-0 bundle
//           (alpha, ln1, ln2, prm q k v wo w1 w2), prm wpe (stage 14), prm
//           whead (stage 15), final LN (type 7), rows pos->x, pix->A, cls->B;
//           weight DMA: PE rows, segment A(0); start (CSR 0x00).
//    layer li : wait K and V planes (kvo tee, S2MM) -> build + stream the 12
//           heads' QKt/SV rows -> segment B(li) -> [li<11] wait CSR 0x18 ==
//           {phase 1, layer li, stage 12} -> bundle(li+1) -> segment A(li+1).
//    end  : HEAD rows; wait done; read x (0x08 = 0) and logits (0x08 = 1).
//  Weight streams carry ~5 % random gaps with -d WS_GAPS, like a DMA.
//  Verdict: per-layer Y peeks, final x + logits via m_y against the image's
//  golden sections, sticky error bits, cycle count, and the number of cycles
//  the engine waited for attention rows (the "PS time" in this model is the
//  generator's own push rate only).
// ============================================================================
`timescale 1ns/1ps
`include "vit_wl_params.vh"

module tb_system;
  localparam BP = 16, R = 4, C = `WL_C;
  localparam M = `VIT_TOKENS, D = `VIT_D, DA = `VIT_D_ATTN, DFF = `VIT_DFF, HEADS = `VIT_HEADS, DH = DA/HEADS;
  localparam NL = 12, LANES = 32, NCLS = 1000;
  localparam integer DW = D/LANES;
  localparam integer RBP = R*BP, NBLK = 2*BP*C;
  reg [8*200:1] IMG, VECP;               // +img=<file> +vec=<dir>

  reg clk = 0, rst_n = 0;
  always #1.665 clk = ~clk;
  integer cyc = 0;
  always @(posedge clk) cyc <= cyc + 1;

  // ---------------- DUT -----------------------------------------------------
  reg          s_w0_tvalid = 0, s_w1_tvalid = 0, s_cc_tvalid = 0;
  reg  [127:0] s_w0_tdata = 0, s_w1_tdata = 0, s_cc_tdata = 0;
  wire         s_w0_tready, s_w1_tready, s_cc_tready;
  wire         m_y_tvalid, m_y_tlast; wire [127:0] m_y_tdata;
  reg          csr_we = 0; reg [7:0] csr_waddr = 0, csr_raddr = 8'h10;
  reg  [31:0]  csr_wdata = 0;  wire [31:0] csr_rdata;
  wire         kvo_tvalid, kvo_tlast; wire [LANES*8-1:0] kvo_tdata;
  wire         kvi_tready;

  wl_system dut (
    .clk(clk), .rst_n(rst_n),
    .s_w0_tvalid(s_w0_tvalid), .s_w0_tready(s_w0_tready), .s_w0_tdata(s_w0_tdata),
    .s_w1_tvalid(s_w1_tvalid), .s_w1_tready(s_w1_tready), .s_w1_tdata(s_w1_tdata),
    .s_cc_tvalid(s_cc_tvalid), .s_cc_tready(s_cc_tready), .s_cc_tdata(s_cc_tdata),
    .s_cc_tlast(1'b0),
    .m_y_tvalid(m_y_tvalid), .m_y_tready(1'b1), .m_y_tdata(m_y_tdata), .m_y_tlast(m_y_tlast),
    .csr_we(csr_we), .csr_waddr(csr_waddr), .csr_wdata(csr_wdata),
    .csr_raddr(csr_raddr), .csr_rdata(csr_rdata),
    .kvo_tvalid(kvo_tvalid), .kvo_tready(1'b1), .kvo_tdata(kvo_tdata), .kvo_tlast(kvo_tlast),
    .kvi_tvalid(1'b0), .kvi_tready(kvi_tready), .kvi_tdata({LANES*8{1'b0}})
  );

  // ---------------- image directory ------------------------------------------
  localparam SEC_W0=1, SEC_W1=2, SEC_PRM=3, SEC_LN=4, SEC_ALPHA=5, SEC_GELU=6, SEC_ROWS=7,
             SEC_LCON=8, SEC_YGOLD=9, SEC_LOGITS=10;
  integer fd, nsec, total, r, i, j;
  reg [7:0] hdr [0:65535];
  integer sec_id [0:255], sec_layer [0:255], sec_stage [0:255], sec_off [0:255], sec_bytes [0:255], sec_aux0 [0:255];
  function integer u32at; input integer o; begin u32at = hdr[o] | (hdr[o+1] << 8) | (hdr[o+2] << 16) | (hdr[o+3] << 24); end endfunction
  function integer find_sec; input integer id, layer, stage; integer k; begin
    find_sec = -1;
    for (k = 0; k < nsec; k = k + 1) if (find_sec < 0 && sec_id[k] == id && sec_layer[k] == layer && sec_stage[k] == stage) find_sec = k;
    if (find_sec < 0) begin $display("TB FATAL: section id %0d layer %0d stage %0d missing", id, layer, stage); $finish; end
  end endfunction

  // ---------------- CSR + s_cc primitives --------------------------------------
  task csr_w; input [7:0] a; input [31:0] d;
    begin @(negedge clk); csr_we = 1; csr_waddr = a; csr_wdata = d; @(negedge clk); csr_we = 0; end
  endtask
  reg [7:0] blob [0:262143];
  integer cc_sent = 0;
  task cc_send; input integer k; integer nb, b, bi; reg [127:0] beat; begin
    if (sec_bytes[k] > 262144) begin $display("TB FATAL: blob %0d too big (%0d B)", k, sec_bytes[k]); $finish; end
    r = $fseek(fd, sec_off[k], 0); r = $fread(blob, fd, 0, sec_bytes[k]);
    nb = (sec_bytes[k] + 15) / 16;
    for (b = 0; b < nb; b = b + 1) begin
      for (bi = 0; bi < 16; bi = bi + 1) beat[bi*8 +: 8] = (b*16+bi < sec_bytes[k]) ? blob[b*16+bi] : 8'h00;
      @(negedge clk); s_cc_tvalid = 1; s_cc_tdata = beat;
      @(posedge clk); while (!s_cc_tready) @(posedge clk);
    end
    @(negedge clk); s_cc_tvalid = 0; s_cc_tdata = 0;
    cc_sent = cc_sent + 1;
  end endtask
  task send_layer_bundle; input integer li; begin
    cc_send(find_sec(SEC_ALPHA, li, 0));
    cc_send(find_sec(SEC_LN, li, 1));
    cc_send(find_sec(SEC_LN, li, 2));
    cc_send(find_sec(SEC_PRM, li, 1));  cc_send(find_sec(SEC_PRM, li, 2));  cc_send(find_sec(SEC_PRM, li, 3));
    cc_send(find_sec(SEC_PRM, li, 7));  cc_send(find_sec(SEC_PRM, li, 10)); cc_send(find_sec(SEC_PRM, li, 12));
  end endtask

  // ======================================================================
  //  DDR model of the kvo capture tee (K plane, then V plane, per layer)
  // ======================================================================
  reg [LANES*8-1:0] ddr_k [0:(DA/32)*M-1];
  reg [LANES*8-1:0] ddr_v [0:(DA/32)*M-1];
  integer kvo_n = 0, planes = 0;
  always @(posedge clk) if (kvo_tvalid) begin
    if (planes % 2 == 0) ddr_k[kvo_n] <= kvo_tdata;
    else                 ddr_v[kvo_n] <= kvo_tdata;
    if (kvo_tlast) begin kvo_n <= 0; planes <= planes + 1; end
    else           kvo_n <= kvo_n + 1;
  end

  // ======================================================================
  //  WEIGHT STREAMS: two row queues -> two AXIS drivers (row i -> stream i%2)
  // ======================================================================
  bit [255:0] q0 [$];
  bit [255:0] q1 [$];
  integer rows_pushed = 0;
  integer attn_rows = 0;
  integer hb_every = 100000, stop_at = 0;
  initial begin if ($value$plusargs("hb=%d", hb_every)) ; if ($value$plusargs("stop_at=%d", stop_at)) ; end
  integer cap_go_n = 0, tlast_n = 0;
  always @(posedge clk) begin if (dut.u_seq.u_cop.cap_go) cap_go_n <= cap_go_n + 1; if (kvo_tvalid && kvo_tlast) tlast_n <= tlast_n + 1; end
  always @(posedge clk) if (cyc % hb_every == 0 && cyc != 0) $display("[%9d] hb: L%0d st%0d ph%0d main.state %0d | cap: go_n %0d busy %b is_v %b t %0d c %0d m_cur %0d CAP_CG %0d | tee: tlast_n %0d planes %0d kvo_n %0d kvo_cnt %0d | ws_ok %b wf_cnt %0d undr %b | pushed %0d q %0d/%0d attn %0d",
    cyc, dut.cur_layer, dut.cur_stage, dut.phase, dut.u_seq.u_main.state, cap_go_n, dut.u_seq.u_cop.cap_busy, dut.u_seq.u_cop.cap_is_v, dut.u_seq.u_cop.cap_t, dut.u_seq.u_cop.cap_c, dut.u_seq.m_cur, dut.u_seq.u_cop.CAP_CG, tlast_n, planes, kvo_n, dut.u_seq.kvo_cnt, dut.ws_ok, dut.wf_cnt, dut.err_undr, rows_pushed, q0.size(), q1.size(), attn_rows);
  always @(posedge clk) if (stop_at != 0 && cyc >= stop_at) begin $display("[%9d] STOP_AT reached", cyc); $finish; end
  //  image weight sections: w0 half -> q0, w1 half -> q1 (64 KB chunks)
  localparam WCH = 65536;
  reg [7:0] wbuf [0:WCH-1];
  //  push one image segment = its w0 half (even rows) and w1 half (odd rows) INTERLEAVED, row by row, as
  //  the two DMAs feed the two streams concurrently. The interleave is required: the queue cap below
  //  (4,096 rows) can be smaller than one half, and the DUT's merge takes the rows of the two streams in
  //  turn, so a whole half pushed first would fill the queue while the merge waits for an odd row.
  reg [7:0] wbuf0 [0:WCH-1];
  reg [7:0] wbuf1 [0:WCH-1];
  task push_segment; input integer layer; input integer stage;
    integer k0, k1, pos, n0, n1, b, bi; reg [255:0] row;
    begin
      k0 = find_sec(SEC_W0, layer, stage); k1 = find_sec(SEC_W1, layer, stage);
      if (sec_bytes[k0] != sec_bytes[k1]) begin $display("TB FATAL: w0/w1 halves differ (%0d vs %0d)", sec_bytes[k0], sec_bytes[k1]); $finish; end
      pos = 0;
      while (pos < sec_bytes[k0]) begin
        n0 = sec_bytes[k0] - pos; if (n0 > WCH) n0 = WCH;
        r = $fseek(fd, sec_off[k0] + pos, 0); r = $fread(wbuf0, fd, 0, n0);
        r = $fseek(fd, sec_off[k1] + pos, 0); r = $fread(wbuf1, fd, 0, n0);
        for (b = 0; b < n0; b = b + 32) begin
          for (bi = 0; bi < 32; bi = bi + 1) row[bi*8 +: 8] = wbuf0[b + bi];
          while (q0.size() + q1.size() > 4096) @(posedge clk);
          q0.push_back(row);
          for (bi = 0; bi < 32; bi = bi + 1) row[bi*8 +: 8] = wbuf1[b + bi];
          q1.push_back(row);
          rows_pushed = rows_pushed + 2;
        end
        pos = pos + n0;
      end
    end
  endtask
  //  the PS K/V re-organization (kinds 6 = K^T, 7 = V)
  integer g_K, g_N, g_head, g_kind;
  function integer wat; input integer k; input integer n;
    begin
      if (k >= g_K || n >= g_N) wat = 0;
      else if (g_kind == 6) wat = $signed(ddr_k[(g_head*2 + k/32)*M + n][(k%32)*8 +: 8]);
      else                  wat = $signed(ddr_v[(g_head*2 + n/32)*M + k][(n%32)*8 +: 8]);
    end
  endfunction
  task gen_run; input integer K; input integer N;
    integer np, nb, nrows, idx, g2, rem, st2, c2, r2, i2, kk, nn, n0, w1v, w2v;
    reg [255:0] row;
    begin
      g_K = K; g_N = N;
      np = (K + RBP - 1)/RBP; nb = (N + NBLK - 1)/NBLK;
      nrows = np*nb*R*BP*C;
      for (idx = 0; idx < nrows; idx = idx + 1) begin
        g2  = idx / (R*BP*C);  rem = idx % (R*BP*C);
        st2 = rem / (C*BP);    c2  = (rem % (C*BP)) / BP;  r2 = rem % BP;
        for (i2 = 0; i2 < BP; i2 = i2 + 1) begin
          kk = (g2 % np)*RBP + st2*BP + i2;  nn = (r2 - i2 + 4*BP) % BP;
          n0  = ((g2/np)*C + c2)*2*BP + 2*nn;
          w1v = wat(kk, n0);  w2v = wat(kk, n0 + 1);
          row[i2*16 +: 16] = {w2v[7:0], w1v[7:0]};
        end
        while (q0.size() + q1.size() > 4096) @(posedge clk);
        if (idx % 2 == 0) q0.push_back(row); else q1.push_back(row);
        rows_pushed = rows_pushed + 1; attn_rows = attn_rows + 1;
      end
    end
  endtask

`ifdef WS_GAPS
  integer gseed = 32'h5EED5EED;
  initial if ($value$plusargs("gseed=%d", gseed)) $display("WS_GAPS seed = %0d", gseed);
  function gap_ok; input dummy; begin gap_ok = ($random(gseed) % 20 != 0); end endfunction
`else
  function gap_ok; input dummy; begin gap_ok = 1'b1; end endfunction
`endif
  reg [255:0] d0_row, d1_row; reg d0_hi = 0, d1_hi = 0, d0_have = 0, d1_have = 0;
  always @(posedge clk) begin
    if (s_w0_tvalid && s_w0_tready) begin
      if (d0_hi) begin d0_have = 0; d0_hi = 0; end else d0_hi = 1;
    end
    if (!d0_have && q0.size() > 0) begin d0_row = q0.pop_front(); d0_have = 1; d0_hi = 0; end
    if (s_w1_tvalid && s_w1_tready) begin
      if (d1_hi) begin d1_have = 0; d1_hi = 0; end else d1_hi = 1;
    end
    if (!d1_have && q1.size() > 0) begin d1_row = q1.pop_front(); d1_have = 1; d1_hi = 0; end
  end
  always @(negedge clk) begin
    s_w0_tvalid = d0_have && gap_ok(0);
    s_w0_tdata  = d0_hi ? d0_row[255:128] : d0_row[127:0];
    s_w1_tvalid = d1_have && gap_ok(0);
    s_w1_tdata  = d1_hi ? d1_row[255:128] : d1_row[127:0];
  end

  //  the weight DMA process (engine order; the pacing of blobs is separate)
  integer gli, gh;
  reg gen_go = 0;
  integer wait_attn = 0;      // cycles the engine spent waiting for ws_ok with an empty FIFO during attention
  always @(posedge clk) if (dut.busy && dut.u_seq.cur_stage >= 4'd5 && dut.u_seq.cur_stage <= 4'd6 && !dut.ws_ok) wait_attn <= wait_attn + 1;
  initial begin
    wait (gen_go);
    push_segment(0, 14);                                   // [PE]
    push_segment(0, 0);                                    // segment A(0)
    for (gli = 0; gli < NL; gli = gli + 1) begin
      wait (planes >= 2*gli + 2);                          // K and V of this layer captured
      for (gh = 0; gh < HEADS; gh = gh + 1) begin
        g_head = gh;
        g_kind = 6; gen_run(DH, M);                        // QKt: W[k=ch][n=tok] = K[tok][ch]
        g_kind = 7; gen_run(M, DH);                        // SV : W[k=tok][n=ch] = V[tok][ch]
      end
      push_segment(gli, 1);                                // segment B(gli)
      if (gli + 1 < NL) push_segment(gli + 1, 0);          // segment A(gli+1)
    end
    push_segment(0, 15);                                   // [HEAD]
    $display("[%9d] PS: weight DMA process done, %0d rows (%0d attention rows built by the PS model)", cyc, rows_pushed, attn_rows);
  end

  // ======================================================================
  //  peek-only per-layer checks
  // ======================================================================
  function integer x0_read; input integer t; input integer ch;
    begin x0_read = dut.u_seq.u_lnb.xbuf[t*DW + ch/32][(ch%32)*8 +: 8]; end
  endfunction
  reg [7:0] k_gold [0:M*D-1];
  integer lerr [0:NL-1];
  integer ce, ct, cch, cli;
  reg [8*256:1] fpc;
  initial begin : CHECKS
    wait (rst_n); @(posedge dut.start);
    for (cli = 0; cli < NL - 1; cli = cli + 1) begin
      while (dut.cur_layer != cli + 1) @(posedge clk);
      while (dut.u_seq.u_cop.res_busy) @(posedge clk);
      repeat (14) @(posedge clk);
      $sformat(fpc, "%0s/L%02d/y_gold.memh", VECP, cli); $readmemh(fpc, k_gold); ce = 0;
      for (ct = 0; ct < M; ct = ct + 1) for (cch = 0; cch < D; cch = cch + 1)
        if (x0_read(ct, cch) !== k_gold[ct*D + cch]) ce = ce + 1;
      lerr[cli] = ce;
      $display("[%9d] === L%0d Y: %0d mismatches %s ===", cyc, cli, ce, ce ? "FAIL" : "(BIT-EXACT)");
    end
  end

  // ---------------- m_y capture -----------------------------------------------
  reg [7:0] y_cap [0:M*D-1];
  integer y_n = 0;
  always @(posedge clk) if (m_y_tvalid) begin : YCAP
    integer k;
    for (k = 0; k < 16; k = k + 1) y_cap[y_n*16 + k] <= m_y_tdata[k*8 +: 8];
    y_n <= y_n + 1;
  end

  // ======================================================================
  //  the PS main program
  // ======================================================================
  integer li, t, k, e, best, bi, nbeats, yv, lw_n, err_tot = 0, err_back = 0;
  reg [31:0] lw;
  initial begin
    if (!$value$plusargs("img=%s", IMG)) IMG = "image.img";    // the run scripts always pass +img
    if (!$value$plusargs("vec=%s", VECP)) VECP = "vectors";    // the run scripts always pass +vec
    fd = $fopen(IMG, "rb");
    if (fd == 0) begin $display("TB FATAL: cannot open %0s", IMG); $finish; end
    r = $fread(hdr, fd, 0, 65536);
    if (u32at(0) !== 32'h32454C57) begin $display("TB FATAL: bad image magic %h", u32at(0)); $finish; end
    nsec = u32at(8); total = u32at(12);
    for (i = 0; i < nsec; i = i + 1) begin
      sec_id[i] = u32at(16+i*32); sec_layer[i] = u32at(20+i*32); sec_stage[i] = u32at(24+i*32);
      sec_off[i] = u32at(28+i*32); sec_bytes[i] = u32at(32+i*32); sec_aux0[i] = u32at(36+i*32);
    end
    $display("image: %0s, %0d sections, %0d bytes", IMG, nsec, total);
    repeat (4) @(posedge clk); rst_n = 1; repeat (4) @(posedge clk);

    // ---- boot ----
    k = find_sec(SEC_LCON, 0, 0); r = $fseek(fd, sec_off[k], 0); r = $fread(blob, fd, 0, sec_bytes[k]);
    lw_n = sec_aux0[k];
    for (i = 0; i < lw_n; i = i + 1) begin lw = {blob[i*4+3], blob[i*4+2], blob[i*4+1], blob[i*4]}; csr_w(8'h0C, lw); end
    csr_w(8'h04, 32'd15);                                  // token merge off
    csr_w(8'h1C, 32'd3);                                   // front + back
    csr_raddr = 8'h1C; @(negedge clk);
    if (csr_rdata[1:0] !== 2'b11) begin $display("FATAL: mode CSR readback %b", csr_rdata[1:0]); $fatal(1); end
    cc_send(find_sec(SEC_GELU, 0, 0));
    send_layer_bundle(0);
    cc_send(find_sec(SEC_PRM, 0, 14));                     // patch-embed region
    cc_send(find_sec(SEC_PRM, 0, 15));                     // head region
    cc_send(find_sec(SEC_LN, 0, 7));                       // final LN
    cc_send(find_sec(SEC_ROWS, 0, 0));                     // pos -> x
    cc_send(find_sec(SEC_ROWS, 0, 1));                     // pixels (image section 1; its dst nibble = B when PE_K > D)
    cc_send(find_sec(SEC_ROWS, 0, 2));                     // CLS row 0 (dst A when PE_K > D)
    gen_go = 1;
    $display("[%9d] === engine_e IMAGE TB (mode A, C=%0d): boot done (%0d lcon words, %0d blobs), start ===", cyc, C, lw_n, cc_sent);
    csr_w(8'h00, 32'd1);

    // ---- one-layer-ahead pacing on CSR 0x18 ----
    csr_raddr = 8'h18;
    for (li = 1; li < NL; li = li + 1) begin
      @(negedge clk);
      while (!(csr_rdata[9:8] == 2'd1 && csr_rdata[3:0] == li - 1 && csr_rdata[7:4] == 4'd12)) @(negedge clk);
      send_layer_bundle(li);
    end

    // ---- completion + readout ----
    csr_raddr = 8'h10; @(negedge clk);
    while (!csr_rdata[0]) @(negedge clk);
    $display("[%9d] done: status 0x%08h, CSR cycles %0d, engine waited %0d cycles for attention rows", cyc, csr_rdata, dut.cycles, wait_attn);
    if (csr_rdata[3:2] != 0) begin $display("  STICKY ERRORS err_ln=%0d err_undr=%0d", csr_rdata[3], csr_rdata[2]); err_tot = err_tot + 1; end
    repeat (8) @(posedge clk);
    y_n = 0; csr_w(8'h08, 32'd0);
    nbeats = M*DW*2;
    while (y_n < nbeats) @(posedge clk);
    repeat (4) @(posedge clk);
    k = find_sec(SEC_YGOLD, 0, 0); r = $fseek(fd, sec_off[k], 0); r = $fread(blob, fd, 0, sec_bytes[k]);
    e = 0; for (t = 0; t < M*D; t = t + 1) if (y_cap[t] !== blob[t]) e = e + 1;
    lerr[NL-1] = e;
    $display("[%9d] === L11 Y (m_y readout vs image y_gold): %0d mismatches %s ===", cyc, e, e ? "FAIL" : "(BIT-EXACT)");
    y_n = 0; csr_w(8'h08, 32'd1);
    while (y_n < 64) @(posedge clk);
    repeat (4) @(posedge clk);
    k = find_sec(SEC_LOGITS, 0, 0); r = $fseek(fd, sec_off[k], 0); r = $fread(blob, fd, 0, sec_bytes[k]);
    e = 0; best = -1; bi = 0;
    for (k = 0; k < NCLS; k = k + 1) begin
      if (y_cap[k] !== blob[k]) e = e + 1;
      yv = y_cap[k]; if (yv > best) begin best = yv; bi = k; end
    end
    $display("[%9d] BACK logits (m_y readout vs image logits_gold): %0d mismatches %s -- predicted class %0d", cyc, e, e ? "FAIL" : "(BIT-EXACT)", bi);
    err_back = e;

    $display("=== SYS IMG E C%0d (mode A) VERDICT ===", C);
    for (li = 0; li < NL; li = li + 1) begin
      $display("   L%02d: %s (%0d)", li, lerr[li] ? "FAIL" : "PASS", lerr[li]);
      err_tot = err_tot + lerr[li];
    end
    $display("   LOGITS: %s (%0d)", err_back ? "FAIL" : "PASS", err_back);
    err_tot = err_tot + err_back;
    $display("TOTAL CYCLES %0d (start->done, CSR cycles register)  =>  %.3f ms @200 MHz;  attention-wait %0d cycles;  %s",
             dut.cycles, dut.cycles / 200000.0, wait_attn, err_tot ? "SYS_IMG_E FAIL" : "SYS_IMG_E PASS");
    $finish;
  end
  initial begin #90_000_000; $display("TB TIMEOUT"); $finish; end   // 90 ms sim time
endmodule
