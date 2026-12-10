// ============================================================================
//  tb_system.v -- system-level test bench of the M3ViT encoder: the protocol of the host application in Verilog,
//  driving wl_system from the memory image file produced by host/build_image.py. The PS model re-organizes the
//  captured K/V planes into attention weight rows (gen_run), and:
//    - 129 tokens, front only (CSR 0x1C = 1): the result is the layer-11 x (no final LN / classifier);
//    - MoE layers (image SEC_MOE sections; CSR 0x20 mask): at the LN2 pause the PS model reads the LN2 rows from
//      region A, computes gate scores / top-2 / Q15 weights in integer arithmetic (moe_int of golden/int_model.py,
//      replayed bit-exact by golden/gen_vectors.py), then per active expert (ascending e): loads its rows into
//      A rows 0..n-1, its FC1/FC2 prm and GELU LUT, pulses x_go(n), waits for the next pause, reads the n output
//      rows and accumulates the combine; finally loads the combined rows into A and resumes (RES2). The weight-DMA
//      thread pushes the experts' weight segments in the same order once the routing is known.
//    This is the reference for the C code of the host application (main.c): same loops, same integer formulas.
//  Checks: LN2 readback, gate top-2 + weights, every expert output, combined rows (vs the vector set), per-layer
//  x peeks, final x via m_y vs the image's y_gold, sticky error bits, cycle count.
//  plusargs: img, vec, nl=<n> (stop after layer n-1's x check), hb, stop_at, gseed (-d WS_GAPS).
// ============================================================================
`timescale 1ns/1ps
`include "vit_wl_params.vh"

module tb_system;
  localparam BP = 16, R = 4, C = `WL_C;
  localparam M = `VIT_TOKENS, D = `VIT_D, DA = `VIT_D_ATTN, DFF = `VIT_DFF, HEADS = `VIT_HEADS, DH = DA/HEADS;
  localparam EH = `VIT_EH, NE = 16;
  localparam NL = 12, LANES = 32;
  localparam integer DW = D/LANES;
  localparam integer RBP = R*BP, NBLK = 2*BP*C;
  reg [8*200:1] IMG, VECP;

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
  //  -d KVO_THROTTLE: the board's wl_top_axi 256b->2x128b gearbox accepts one K/V capture beat per 3 cycles
`ifdef KVO_THROTTLE
  wire         kvo_rdy = (cyc % 3 == 0);
`else
  wire         kvo_rdy = 1'b1;
`endif

  wl_system dut (
    .clk(clk), .rst_n(rst_n),
    .s_w0_tvalid(s_w0_tvalid), .s_w0_tready(s_w0_tready), .s_w0_tdata(s_w0_tdata),
    .s_w1_tvalid(s_w1_tvalid), .s_w1_tready(s_w1_tready), .s_w1_tdata(s_w1_tdata),
    .s_cc_tvalid(s_cc_tvalid), .s_cc_tready(s_cc_tready), .s_cc_tdata(s_cc_tdata),
    .s_cc_tlast(1'b0),
    .m_y_tvalid(m_y_tvalid), .m_y_tready(1'b1), .m_y_tdata(m_y_tdata), .m_y_tlast(m_y_tlast),
    .csr_we(csr_we), .csr_waddr(csr_waddr), .csr_wdata(csr_wdata),
    .csr_raddr(csr_raddr), .csr_rdata(csr_rdata),
    .kvo_tvalid(kvo_tvalid), .kvo_tready(kvo_rdy), .kvo_tdata(kvo_tdata), .kvo_tlast(kvo_tlast),
    .kvi_tvalid(1'b0), .kvi_tready(kvi_tready), .kvi_tdata({LANES*8{1'b0}})
  );

  // ---------------- image directory ------------------------------------------
  localparam SEC_W0=1, SEC_W1=2, SEC_PRM=3, SEC_LN=4, SEC_ALPHA=5, SEC_GELU=6, SEC_ROWS=7,
             SEC_LCON=8, SEC_YGOLD=9, SEC_MOE=11;
  localparam NSECMAX = 1024;
  integer fd, nsec, total, r, i, j;
  reg [7:0] hdr [0:65535];
  integer sec_id [0:NSECMAX-1], sec_layer [0:NSECMAX-1], sec_stage [0:NSECMAX-1], sec_off [0:NSECMAX-1],
          sec_bytes [0:NSECMAX-1], sec_aux0 [0:NSECMAX-1];
  function integer u32at; input integer o; begin u32at = hdr[o] | (hdr[o+1] << 8) | (hdr[o+2] << 16) | (hdr[o+3] << 24); end endfunction
  function integer find_sec; input integer id, layer, stage; integer k; begin
    find_sec = -1;
    for (k = 0; k < nsec; k = k + 1) if (find_sec < 0 && sec_id[k] == id && sec_layer[k] == layer && sec_stage[k] == stage) find_sec = k;
    if (find_sec < 0) begin $display("TB FATAL: section id %0d layer %0d stage %0d missing", id, layer, stage); $finish; end
  end endfunction
  function integer has_sec; input integer id, layer, stage; integer k; begin
    has_sec = 0;
    for (k = 0; k < nsec; k = k + 1) if (sec_id[k] == id && sec_layer[k] == layer && sec_stage[k] == stage) has_sec = 1;
  end endfunction
  reg moe [0:NL-1];

  // ---------------- CSR + s_cc primitives --------------------------------------
  task csr_w; input [7:0] a; input [31:0] d;
    begin @(negedge clk); csr_we = 1; csr_waddr = a; csr_wdata = d; @(negedge clk); csr_we = 0; end
  endtask
  reg [7:0] blob [0:262143];
  integer cc_sent = 0;
  task cc_beats; input integer nbytes; integer nb, b, bi; reg [127:0] beat; begin   // send blob[0..nbytes-1]
    nb = (nbytes + 15) / 16;
    for (b = 0; b < nb; b = b + 1) begin
      for (bi = 0; bi < 16; bi = bi + 1) beat[bi*8 +: 8] = (b*16+bi < nbytes) ? blob[b*16+bi] : 8'h00;
      @(negedge clk); s_cc_tvalid = 1; s_cc_tdata = beat;
      @(posedge clk); while (!s_cc_tready) @(posedge clk);
    end
    @(negedge clk); s_cc_tvalid = 0; s_cc_tdata = 0;
    cc_sent = cc_sent + 1;
  end endtask
  task cc_send; input integer k; begin
    if (sec_bytes[k] > 262144) begin $display("TB FATAL: blob %0d too big (%0d B)", k, sec_bytes[k]); $finish; end
    r = $fseek(fd, sec_off[k], 0); r = $fread(blob, fd, 0, sec_bytes[k]);
    cc_beats(sec_bytes[k]);
  end endtask
  //  layer bundle: everything of layer li that may land while the previous layer still runs; w1/w2 of a dense
  //  layer that follows an MoE layer are sent after the MoE resume (the experts use those prm regions)
  task send_bundle_pre; input integer li; begin
    cc_send(find_sec(SEC_ALPHA, li, 0));
    cc_send(find_sec(SEC_LN, li, 1));
    cc_send(find_sec(SEC_LN, li, 2));
    cc_send(find_sec(SEC_PRM, li, 1));  cc_send(find_sec(SEC_PRM, li, 2));  cc_send(find_sec(SEC_PRM, li, 3));
    cc_send(find_sec(SEC_PRM, li, 7));
  end endtask
  task send_bundle_ffn; input integer li; begin
    if (!moe[li]) begin cc_send(find_sec(SEC_PRM, li, 10)); cc_send(find_sec(SEC_PRM, li, 12)); end
  end endtask
  //  type 5 rows from y-capture-format bytes: rows[t*D + ch] -> region A rows 0..n-1
  reg [7:0] rows_src [0:M*D-1];
  task send_rows_a; input integer n; reg [63:0] h; integer t; begin
    h = {16'hC0DE, 4'd5, 4'd1, 4'd0, 4'd0, 32'd0} | (n*DW*4);
    for (t = 0; t < 8; t = t + 1) begin blob[t] = h[t*8 +: 8]; blob[8+t] = 8'h00; end
    for (t = 0; t < n*D; t = t + 1) blob[16 + t] = rows_src[t];
    cc_beats(16 + n*D);
  end endtask

  // ======================================================================
  //  DDR model of the kvo capture tee (K plane, then V plane, per layer)
  // ======================================================================
  reg [LANES*8-1:0] ddr_k [0:(DA/32)*M-1];
  reg [LANES*8-1:0] ddr_v [0:(DA/32)*M-1];
  integer kvo_n = 0, planes = 0;
  always @(posedge clk) if (kvo_tvalid && kvo_rdy) begin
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
  integer hb_every = 100000, stop_at = 0, nl_stop = NL;
  initial begin if ($value$plusargs("hb=%d", hb_every)) ; if ($value$plusargs("stop_at=%d", stop_at)) ;
                if ($value$plusargs("nl=%d", nl_stop)) ; end
  always @(posedge clk) if (cyc % hb_every == 0 && cyc != 0) $display("[%9d] hb: L%0d st%0d ph%0d main.state %0d xpause %b xmode %b m_cur %0d | planes %0d | ws_ok %b wf_cnt %0d undr %b | pushed %0d q %0d/%0d",
    cyc, dut.cur_layer, dut.cur_stage, dut.phase, dut.u_seq.u_main.state, dut.x_pause_w, dut.u_seq.u_main.xmode, dut.u_seq.m_cur,
    planes, dut.ws_ok, dut.wf_cnt, dut.err_undr, rows_pushed, q0.size(), q1.size());
  always @(posedge clk) if (stop_at != 0 && cyc >= stop_at) begin $display("[%9d] STOP_AT reached", cyc); $finish; end
  localparam WCH = 65536;
  reg [7:0] wbuf0 [0:WCH-1];
  reg [7:0] wbuf1 [0:WCH-1];
  task push_segment; input integer layer; input integer stage;
    integer k0, k1, pos, n0, b, bi; reg [255:0] row;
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

  //  the weight DMA process (engine order). MoE layers: segment B = wo, then the experts in the PS's run order,
  //  published by the PS main program once the gate has run (xq_ready).
  integer gli, gh, xk;
  reg gen_go = 0;
  reg     xq_ready [0:NL-1];
  integer xq_n [0:NL-1];
  integer xq_e [0:NL*NE-1];
  integer wait_attn = 0;
  always @(posedge clk) if (dut.busy && dut.u_seq.cur_stage >= 4'd5 && dut.u_seq.cur_stage <= 4'd6 && !dut.ws_ok) wait_attn <= wait_attn + 1;
  initial begin
    for (gli = 0; gli < NL; gli = gli + 1) xq_ready[gli] = 0;
    wait (gen_go);
    push_segment(0, 14);                                   // [PE]
    push_segment(0, 0);                                    // segment A(0)
    for (gli = 0; gli < NL; gli = gli + 1) begin
      wait (planes >= 2*gli + 2);
      for (gh = 0; gh < HEADS; gh = gh + 1) begin
        g_head = gh;
        g_kind = 6; gen_run(DH, M);
        g_kind = 7; gen_run(M, DH);
      end
      push_segment(gli, 1);                                // segment B(gli): wo [+ w1 w2 when dense]
      if (moe[gli]) begin
        wait (xq_ready[gli]);
        for (xk = 0; xk < xq_n[gli]; xk = xk + 1) push_segment(gli, 16 + xq_e[gli*NE + xk]);
      end
      if (gli + 1 < NL) push_segment(gli + 1, 0);
    end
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
  integer merr [0:NL-1];
  integer ce, ct, cch, cli, err_tot = 0;
  reg [8*256:1] fpc;
  integer cyc_start = 0;
  task verdict_and_finish; input integer nlv; integer q; begin
    $display("=== SYS IMG M3 (option A, C=%0d) VERDICT (%0d layers) ===", C, nlv);
    for (q = 0; q < nlv; q = q + 1) begin
      $display("   L%02d: %s (x %0d%s)", q, (lerr[q] || merr[q]) ? "FAIL" : "PASS", lerr[q],
               moe[q] ? $sformatf(", MoE checks %0d", merr[q]) : "");
      err_tot = err_tot + lerr[q] + merr[q];
    end
    $display("TOTAL CYCLES %0d (start->%s)  =>  %.3f ms @200 MHz;  attention-wait %0d cycles;  %s",
             (nlv == NL) ? dut.cycles : cyc - cyc_start, (nlv == NL) ? "done, CSR cycles register" : "stop, TB cycles",
             ((nlv == NL) ? dut.cycles : cyc - cyc_start) / 200000.0, wait_attn, err_tot ? "SYS_IMG_M3 FAIL" : "SYS_IMG_M3 PASS");
    $finish;
  end endtask
  initial begin : CHECKS
    for (cli = 0; cli < NL; cli = cli + 1) begin lerr[cli] = 0; merr[cli] = 0; end
    wait (rst_n); @(posedge dut.start); cyc_start = cyc;
    for (cli = 0; cli < NL - 1; cli = cli + 1) begin
      while (dut.cur_layer != cli + 1) @(posedge clk);
      while (dut.u_seq.u_cop.res_busy) @(posedge clk);
      repeat (14) @(posedge clk);
      $sformat(fpc, "%0s/L%02d/y_gold.memh", VECP, cli); $readmemh(fpc, k_gold); ce = 0;
      for (ct = 0; ct < M; ct = ct + 1) for (cch = 0; cch < D; cch = cch + 1)
        if (x0_read(ct, cch) !== k_gold[ct*D + cch]) ce = ce + 1;
      lerr[cli] = ce;
      $display("[%9d] === L%0d Y: %0d mismatches %s ===", cyc, cli, ce, ce ? "FAIL" : "(BIT-EXACT)");
      if (cli + 1 >= nl_stop) verdict_and_finish(cli + 1);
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
  //  region-A readout of n rows (MoE pause) -> y_cap[t*D + ch]
  task read_a; input integer n; begin
    y_n = 0; csr_w(8'h08, (n << 16) | 2);
    while (y_n < n*DW*2) @(posedge clk);
    repeat (4) @(posedge clk);
  end endtask
  task wait_pause; input integer level; begin   // CSR 0x10 bit 4
    csr_raddr = 8'h10; @(negedge clk);
    while (csr_rdata[4] !== level[0]) @(negedge clk);
  end endtask

  // ======================================================================
  //  MoE PS model (integer, = moe_int of golden/int_model.py / golden/gen_vectors.py replay)
  // ======================================================================
  integer zp3, cM0, cSH, zp_o, zp_y;
  integer gw [0:NE*D-1];
  integer gbv [0:NE-1], gm0 [0:NE-1], gsh [0:NE-1];
  longint etab [0:4095];
  integer scv [0:M*NE-1];
  integer ti0 [0:M-1], ti1 [0:M-1];
  longint wq0 [0:M-1], wq1 [0:M-1];
  longint accy [0:M*D-1];
  reg [7:0] ln2r [0:M*D-1];
  reg [7:0] g_ln2 [0:M*D-1];
  reg [7:0] g_ti [0:2*M-1];
  reg [15:0] g_w [0:2*M-1];
  reg [7:0] g_out [0:M*D-1];
  reg [7:0] g_y [0:M*D-1];
  integer xt [0:M-1];
  function integer i32b; input integer o; begin i32b = blob[o] | (blob[o+1] << 8) | (blob[o+2] << 16) | (blob[o+3] << 24); end endfunction
  task moe_layer; input integer li;
    integer k, t, e, c, mx, e1, e2, n, sl, nerr, ne_act, ein, eout, ey;
    longint acc, p, s, key, kb, ev, esum;
    begin
      // ---- constants of this layer ----
      k = find_sec(SEC_MOE, li, 0); r = $fseek(fd, sec_off[k], 0); r = $fread(blob, fd, 0, sec_bytes[k]);
      zp3 = i32b(0); cM0 = i32b(4); cSH = i32b(8); zp_o = i32b(12); zp_y = i32b(16);
      if (i32b(20) != NE || i32b(24) != EH || i32b(28) != D) begin $display("TB FATAL: MoE section shape"); $finish; end
      for (k = 0; k < NE*D; k = k + 1) gw[k] = $signed(blob[32 + k]);
      for (e = 0; e < NE; e = e + 1) begin
        gbv[e] = i32b(32 + NE*D + 4*e); gm0[e] = i32b(32 + NE*D + 64 + 4*e); gsh[e] = i32b(32 + NE*D + 128 + 4*e);
      end
      for (k = 0; k < 4096; k = k + 1) etab[k] = i32b(32 + NE*D + 192 + 4*k);
      // ---- LN2 rows from region A ----
      read_a(M);
      for (k = 0; k < M*D; k = k + 1) ln2r[k] = y_cap[k];
      $sformat(fpc, "%0s/L%02d/MOE/ln2_gold.memh", VECP, li); $readmemh(fpc, g_ln2);
      nerr = 0; for (k = 0; k < M*D; k = k + 1) if (ln2r[k] !== g_ln2[k]) nerr = nerr + 1;
      $display("[%9d] MOE L%0d: LN2 readback %0d mismatches", cyc, li, nerr); merr[li] = merr[li] + nerr;
      // ---- gate scores (12-bit), top-2 (ties -> lower expert), Q15 weights ----
      for (t = 0; t < M; t = t + 1) begin
        for (e = 0; e < NE; e = e + 1) begin
          acc = gbv[e];
          for (c = 0; c < D; c = c + 1) acc = acc + (longint'(ln2r[t*D + c]) - zp3) * gw[e*D + c];
          p = acc * gm0[e] + (longint'(1) << (14 + gsh[e]));
          s = p >>> (15 + gsh[e]);
          if (s > 2047) s = 2047; if (s < -2048) s = -2048;
          scv[t*NE + e] = s;
        end
        e1 = -1; kb = 0;
        for (e = 0; e < NE; e = e + 1) begin key = longint'(scv[t*NE + e]) * 16 + (NE - 1 - e); if (e1 < 0 || key > kb) begin kb = key; e1 = e; end end
        e2 = -1; kb = 0;
        for (e = 0; e < NE; e = e + 1) if (e != e1) begin key = longint'(scv[t*NE + e]) * 16 + (NE - 1 - e); if (e2 < 0 || key > kb) begin kb = key; e2 = e; end end
        mx = scv[t*NE + e1];
        esum = 0;
        for (e = 0; e < NE; e = e + 1) begin k = mx - scv[t*NE + e]; if (k > 4095) k = 4095; esum = esum + etab[k]; end
        k = mx - scv[t*NE + e1]; ev = etab[k];                    wq0[t] = (ev << 15) / esum;
        k = mx - scv[t*NE + e2]; if (k > 4095) k = 4095; ev = etab[k]; wq1[t] = (ev << 15) / esum;
        ti0[t] = e1; ti1[t] = e2;
      end
      $sformat(fpc, "%0s/L%02d/MOE/ti_gold.memh", VECP, li); $readmemh(fpc, g_ti);
      $sformat(fpc, "%0s/L%02d/MOE/w_gold.memh", VECP, li); $readmemh(fpc, g_w);
      nerr = 0;
      for (t = 0; t < M; t = t + 1)
        if (g_ti[2*t] != ti0[t] || g_ti[2*t+1] != ti1[t] || g_w[2*t] != wq0[t] || g_w[2*t+1] != wq1[t]) nerr = nerr + 1;
      $display("[%9d] MOE L%0d: gate top-2 + Q15 weights: %0d token mismatches", cyc, li, nerr); merr[li] = merr[li] + nerr;
      // ---- expert run order (ascending e, active only) -> weight-DMA thread ----
      xq_n[li] = 0;
      for (e = 0; e < NE; e = e + 1) begin
        n = 0; for (t = 0; t < M; t = t + 1) if (ti0[t] == e || ti1[t] == e) n = n + 1;
        if (n > 0) begin xq_e[li*NE + xq_n[li]] = e; xq_n[li] = xq_n[li] + 1; end
      end
      xq_ready[li] = 1;
      for (k = 0; k < M*D; k = k + 1) accy[k] = 0;
      ne_act = 0; eout = 0;
      for (k = 0; k < xq_n[li]; k = k + 1) begin
        e = xq_e[li*NE + k];
        n = 0; for (t = 0; t < M; t = t + 1) if (ti0[t] == e || ti1[t] == e) begin xt[n] = t; n = n + 1; end
        for (t = 0; t < n; t = t + 1) for (c = 0; c < D; c = c + 1) rows_src[t*D + c] = ln2r[xt[t]*D + c];
        send_rows_a(n);
        cc_send(find_sec(SEC_PRM, li, 32 + e));
        cc_send(find_sec(SEC_PRM, li, 64 + e));
        cc_send(find_sec(SEC_GELU, li, 16 + e));
        csr_w(8'h24, n);
        wait_pause(0); wait_pause(1);
        read_a(n);
        $sformat(fpc, "%0s/L%02d/E%02d/out_gold.memh", VECP, li, e); $readmemh(fpc, g_out);
        nerr = 0; for (t = 0; t < n*D; t = t + 1) if (y_cap[t] !== g_out[t]) nerr = nerr + 1;
        eout = eout + nerr;
        for (t = 0; t < n; t = t + 1) begin
          for (c = 0; c < D; c = c + 1)
            accy[xt[t]*D + c] = accy[xt[t]*D + c] + ((ti0[xt[t]] == e) ? wq0[xt[t]] : wq1[xt[t]]) * (longint'(y_cap[t*D + c]) - zp_o);
        end
        ne_act = ne_act + 1;
      end
      $display("[%9d] MOE L%0d: %0d experts run, expert outputs %0d mismatches", cyc, li, ne_act, eout); merr[li] = merr[li] + eout;
      // ---- combine -> A, next-layer bundle (no w1/w2 yet), resume ----
      $sformat(fpc, "%0s/L%02d/MOE/y_gold.memh", VECP, li); $readmemh(fpc, g_y);
      nerr = 0;
      for (k = 0; k < M*D; k = k + 1) begin
        s = ((accy[k] * cM0 + (longint'(1) << (14 + cSH))) >>> (15 + cSH)) + zp_y;
        if (s < 0) s = 0; if (s > 255) s = 255;
        rows_src[k] = s[7:0];
        if (rows_src[k] !== g_y[k]) nerr = nerr + 1;
      end
      $display("[%9d] MOE L%0d: combined rows %0d mismatches", cyc, li, nerr); merr[li] = merr[li] + nerr;
      send_rows_a(M);
      if (li + 1 < NL) send_bundle_pre(li + 1);
      csr_w(8'h28, 1);
      if (li + 1 < NL) send_bundle_ffn(li + 1);
    end
  endtask

  // ======================================================================
  //  the PS main program
  // ======================================================================
  integer li, t, k, e, nbeats, lw_n, mm;
  reg [31:0] lw;
  initial begin
    if (!$value$plusargs("img=%s", IMG)) IMG = "image.img";    // the run scripts always pass +img
    if (!$value$plusargs("vec=%s", VECP)) VECP = "vectors";    // the run scripts always pass +vec
    fd = $fopen(IMG, "rb");
    if (fd == 0) begin $display("TB FATAL: cannot open %0s", IMG); $finish; end
    r = $fread(hdr, fd, 0, 65536);
    if (u32at(0) !== 32'h32454C57) begin $display("TB FATAL: bad image magic %h", u32at(0)); $finish; end
    nsec = u32at(8); total = u32at(12);
    if (nsec > NSECMAX || 16 + 32*nsec > 65536) begin $display("TB FATAL: %0d sections", nsec); $finish; end
    for (i = 0; i < nsec; i = i + 1) begin
      sec_id[i] = u32at(16+i*32); sec_layer[i] = u32at(20+i*32); sec_stage[i] = u32at(24+i*32);
      sec_off[i] = u32at(28+i*32); sec_bytes[i] = u32at(32+i*32); sec_aux0[i] = u32at(36+i*32);
    end
    mm = 0;
    for (li = 0; li < NL; li = li + 1) begin moe[li] = has_sec(SEC_MOE, li, 0); if (moe[li]) mm = mm | (1 << li); end
    $display("image: %0s, %0d sections, %0d bytes, MoE mask 0x%03h, M=%0d D=%0d EH=%0d", IMG, nsec, total, mm, M, D, EH);
    repeat (4) @(posedge clk); rst_n = 1; repeat (4) @(posedge clk);

    // ---- boot ----
    k = find_sec(SEC_LCON, 0, 0); r = $fseek(fd, sec_off[k], 0); r = $fread(blob, fd, 0, sec_bytes[k]);
    lw_n = sec_aux0[k];
    for (i = 0; i < lw_n; i = i + 1) begin lw = {blob[i*4+3], blob[i*4+2], blob[i*4+1], blob[i*4]}; csr_w(8'h0C, lw); end
    csr_w(8'h04, 32'd15);                                  // token merge off
    csr_w(8'h1C, 32'd1);                                   // front only (encoder output = layer-11 x)
    csr_w(8'h20, mm);                                      // MoE layers
    cc_send(find_sec(SEC_GELU, 0, 0));
    send_bundle_pre(0); send_bundle_ffn(0);
    cc_send(find_sec(SEC_PRM, 0, 14));                     // patch-embed region
    cc_send(find_sec(SEC_ROWS, 0, 0));                     // pos -> x
    cc_send(find_sec(SEC_ROWS, 0, 1));                     // pixels -> B (PE_K > D)
    cc_send(find_sec(SEC_ROWS, 0, 2));                     // CLS row 0 -> A
    gen_go = 1;
    $display("[%9d] === M3ViT IMAGE TB (option A, C=%0d): boot done (%0d lcon words, %0d blobs), start ===", cyc, C, lw_n, cc_sent);
    csr_w(8'h00, 32'd1);

    // ---- per layer: dense = one-layer-ahead pacing on CSR 0x18; MoE = the PS steps at the pauses ----
    for (li = 0; li < NL; li = li + 1) begin
      if (moe[li]) begin
        wait_pause(1);
        moe_layer(li);
      end else if (li + 1 < NL) begin
        csr_raddr = 8'h18; @(negedge clk);
        while (!(csr_rdata[9:8] == 2'd1 && csr_rdata[3:0] == li && csr_rdata[7:4] == 4'd12)) @(negedge clk);
        send_bundle_pre(li + 1); send_bundle_ffn(li + 1);
      end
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
    verdict_and_finish(NL);
  end
  initial begin #200_000_000; $display("TB TIMEOUT"); $finish; end   // 200 ms sim time
endmodule
