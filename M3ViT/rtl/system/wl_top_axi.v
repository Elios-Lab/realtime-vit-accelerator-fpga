// ============================================================================
//  wl_top_axi.v -- top of the accelerator in the Vivado block design: an
//  AXI4-Lite / AXI4-Stream wrapper around wl_system.
//
//  This wrapper adds only what the block design needs:
//    * a hand-written AXI4-Lite slave driving the core's csr_* port, and
//    * X_INTERFACE attributes so Vivado infers the AXIS ports and the
//      AXI-Lite port as interfaces when the module is added by reference.
//
//  CSR map (byte offsets; decoded in wl_system, whose header lists every
//  register):
//    0x00 W  start (write-any pulses)      0x04 W  merge_after[3:0]
//    0x08 W  y-read command (pulse)
//    0x0C W  lcon {value[31:14] = 18b, idx[8:0]}, idx = layer*32 + slot
//            (30 slots/layer -- see the wl_system slot table)
//    0x10 R  status {err_ln, err_undr, busy, done}
//    0x14 R  cycles  (hardware latency counter)
//    0x18 R  {phase, cur_stage, cur_layer}  (blob-delivery protocol poll)
//    0x1C W/R mode {run_back, run_front}
//
//  Single outstanding transaction, always OKAY. The AXI-Lite path is control
//  only; it is never in the data path.
// ============================================================================
`include "vit_wl_params.vh"

module wl_top_axi #(
  parameter BP    = `WL_B,
  parameter R     = `WL_R,
  parameter C     = `WL_C,
  parameter MTOK  = `VIT_TOKENS,
  parameter D     = `VIT_D,
  parameter DFF   = `VIT_DFF,
  parameter LANES = 32,
  parameter A_W   = `A_W,
  parameter WS_HEADROOM = 384
)(
  //  No FREQ_HZ here: the PS clock is not an exact round value (IOPLL
  //  granularity, for example 299.970032 MHz for a 300 MHz request), and a
  //  pinned FREQ_HZ then fails BD validation with [BD 41-237] FREQ_HZ
  //  mismatch on every interface. Left unset, the BD propagates the true
  //  clock frequency onto all associated interfaces.
  (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:s_w0:s_w1:s_cc:m_y:m_kv:s_kv, ASSOCIATED_RESET aresetn" *)
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
  input  wire        aclk,
  (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
  input  wire        aresetn,

  // ---------------- AXI4-Lite control ----------------
  input  wire [31:0] s_axi_awaddr,
  input  wire        s_axi_awvalid,
  output reg         s_axi_awready,
  input  wire [31:0] s_axi_wdata,
  input  wire [3:0]  s_axi_wstrb,
  input  wire        s_axi_wvalid,
  output reg         s_axi_wready,
  output reg  [1:0]  s_axi_bresp,
  output reg         s_axi_bvalid,
  input  wire        s_axi_bready,
  input  wire [31:0] s_axi_araddr,
  input  wire        s_axi_arvalid,
  output reg         s_axi_arready,
  output reg  [31:0] s_axi_rdata,
  output reg  [1:0]  s_axi_rresp,
  output reg         s_axi_rvalid,
  input  wire        s_axi_rready,

  // ---------------- weight streams (from MM2S DMA) ----------------
  input  wire         s_w0_tvalid,
  output wire         s_w0_tready,
  input  wire [127:0] s_w0_tdata,
  input  wire         s_w0_tlast,        // accepted and ignored: the weight
                                         // stream is framed by run length,
                                         // not by TLAST (DMA always drives it)
  input  wire         s_w1_tvalid,
  output wire         s_w1_tready,
  input  wire [127:0] s_w1_tdata,
  input  wire         s_w1_tlast,

  // ---------------- const/control stream ----------------
  input  wire         s_cc_tvalid,
  output wire         s_cc_tready,
  input  wire [127:0] s_cc_tdata,
  input  wire         s_cc_tlast,

  // ---------------- result stream (to S2MM DMA) ----------------
  output wire         m_y_tvalid,
  input  wire         m_y_tready,
  output wire [127:0] m_y_tdata,
  output wire         m_y_tlast,

  // ---------------- K/V staging streams ----------------
  //  m_kv: K/V capture -> DDR (S2MM). 256b core beats are gearboxed to
  //  two 128b bus beats (lo half first) to match the 128b DMA data path
  //  used by every other stream in the BD. TLAST marks plane end.
  //  s_kv: DDR -> core (MM2S), same 2-beat framing, lo half first.
  output wire         m_kv_tvalid,
  input  wire         m_kv_tready,
  output wire [127:0] m_kv_tdata,
  output wire         m_kv_tlast,
  input  wire         s_kv_tvalid,
  output wire         s_kv_tready,
  input  wire [127:0] s_kv_tdata
);

  // ---- 256b core <-> 128b bus gearboxes for the K/V staging streams ----
  //  OUT: hold one 256b core beat, emit lo then hi 128b bus beats.
  wire         kvo_v, kvo_r, kvo_l;
  wire [255:0] kvo_d;
  reg          kvo_have, kvo_hi, kvo_last_q;
  reg  [255:0] kvo_hold;
  assign kvo_r       = !kvo_have;
  assign m_kv_tvalid = kvo_have;
  assign m_kv_tdata  = kvo_hi ? kvo_hold[255:128] : kvo_hold[127:0];
  assign m_kv_tlast  = kvo_hi && kvo_last_q;
  always @(posedge aclk) begin
    if (!aresetn) begin kvo_have <= 1'b0; kvo_hi <= 1'b0; kvo_last_q <= 1'b0; end
    else begin
      if (kvo_v && kvo_r) begin
        kvo_hold <= kvo_d; kvo_last_q <= kvo_l; kvo_have <= 1'b1; kvo_hi <= 1'b0;
      end else if (kvo_have && m_kv_tready) begin
        if (!kvo_hi) kvo_hi <= 1'b1;
        else begin kvo_have <= 1'b0; kvo_hi <= 1'b0; end
      end
    end
  end
  //  IN: assemble two 128b bus beats (lo first) into one 256b core beat.
  wire         kvi_v, kvi_r;
  wire [255:0] kvi_d;
  reg          kvi_havelo, kvi_full;
  reg  [127:0] kvi_lo, kvi_hi_q;
  assign s_kv_tready = !kvi_full;
  assign kvi_v = kvi_full;
  assign kvi_d = {kvi_hi_q, kvi_lo};
  always @(posedge aclk) begin
    if (!aresetn) begin kvi_havelo <= 1'b0; kvi_full <= 1'b0; end
    else begin
      if (s_kv_tvalid && s_kv_tready) begin
        if (!kvi_havelo) begin kvi_lo <= s_kv_tdata; kvi_havelo <= 1'b1; end
        else begin kvi_hi_q <= s_kv_tdata; kvi_full <= 1'b1; kvi_havelo <= 1'b0; end
      end
      if (kvi_full && kvi_r) kvi_full <= 1'b0;
    end
  end

  wire        csr_we;
  wire [7:0]  csr_waddr;
  wire [31:0] csr_wdata;
  wire [7:0]  csr_raddr;
  wire [31:0] csr_rdata;

  // ------------------------------------------------------------------
  //  the system core (wl_system)
  // ------------------------------------------------------------------
  wl_system #(
    .BP(BP), .R(R), .C(C), .MTOK(MTOK), .D(D), .DFF(DFF),
    .LANES(LANES), .A_W(A_W), .WS_HEADROOM(WS_HEADROOM)
  ) u_sys (
    .clk(aclk), .rst_n(aresetn),
    .s_w0_tvalid(s_w0_tvalid), .s_w0_tready(s_w0_tready), .s_w0_tdata(s_w0_tdata),
    .s_w1_tvalid(s_w1_tvalid), .s_w1_tready(s_w1_tready), .s_w1_tdata(s_w1_tdata),
    .s_cc_tvalid(s_cc_tvalid), .s_cc_tready(s_cc_tready), .s_cc_tdata(s_cc_tdata),
    .s_cc_tlast(s_cc_tlast),
    .m_y_tvalid(m_y_tvalid), .m_y_tready(m_y_tready), .m_y_tdata(m_y_tdata),
    .m_y_tlast(m_y_tlast),
    .kvo_tvalid(kvo_v), .kvo_tready(kvo_r), .kvo_tdata(kvo_d),
    .kvo_tlast(kvo_l),
    .kvi_tvalid(kvi_v), .kvi_tready(kvi_r), .kvi_tdata(kvi_d),
    .csr_we(csr_we), .csr_waddr(csr_waddr), .csr_wdata(csr_wdata),
    .csr_raddr(csr_raddr), .csr_rdata(csr_rdata)
  );

  // ------------------------------------------------------------------
  //  AXI4-Lite write channel -> csr_we/waddr/wdata
  // ------------------------------------------------------------------
  reg        aw_hs, w_hs;
  reg [7:0]  awaddr_q;
  reg [31:0] wdata_q;
  reg        we_r;

  assign csr_we    = we_r;
  assign csr_waddr = awaddr_q;
  assign csr_wdata = wdata_q;

  always @(posedge aclk) begin
    if (!aresetn) begin
      s_axi_awready <= 1'b0; s_axi_wready <= 1'b0;
      s_axi_bvalid  <= 1'b0; s_axi_bresp  <= 2'b00;
      aw_hs <= 1'b0; w_hs <= 1'b0; awaddr_q <= 8'd0; wdata_q <= 32'd0;
      we_r  <= 1'b0;
    end else begin
      s_axi_awready <= 1'b0;
      s_axi_wready  <= 1'b0;
      we_r          <= 1'b0;            // csr_we is a single-cycle pulse

      if (s_axi_awvalid && !aw_hs && !s_axi_bvalid) begin
        s_axi_awready <= 1'b1; aw_hs <= 1'b1;
        awaddr_q      <= s_axi_awaddr[7:0];
      end
      if (s_axi_wvalid && !w_hs && !s_axi_bvalid) begin
        s_axi_wready <= 1'b1; w_hs <= 1'b1;
        wdata_q      <= s_axi_wdata;
      end
      // both halves seen -> issue the CSR write and the write response.
      // wstrb is ignored: every CSR register is written as a full word.
      if (aw_hs && w_hs && !s_axi_bvalid) begin
        aw_hs <= 1'b0; w_hs <= 1'b0;
        we_r  <= 1'b1;
        s_axi_bvalid <= 1'b1; s_axi_bresp <= 2'b00;
      end
      if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;
    end
  end

  // ------------------------------------------------------------------
  //  AXI4-Lite read channel -> csr_raddr/rdata (core decode is combinational)
  // ------------------------------------------------------------------
  reg [7:0] araddr_q;
  assign csr_raddr = araddr_q;

  always @(posedge aclk) begin
    if (!aresetn) begin
      s_axi_arready <= 1'b0; s_axi_rvalid <= 1'b0;
      s_axi_rresp   <= 2'b00; s_axi_rdata <= 32'd0; araddr_q <= 8'd0;
    end else begin
      s_axi_arready <= 1'b0;
      if (s_axi_arvalid && !s_axi_rvalid && !s_axi_arready) begin
        s_axi_arready <= 1'b1;
        araddr_q      <= s_axi_araddr[7:0];
      end
      // On the ARREADY cycle araddr_q has already settled (captured on the
      // previous edge; the master must hold ARADDR while ARVALID is high),
      // so the core's combinational csr_rdata is valid NOW. Latch data and
      // valid together -- asserting RVALID a cycle early would present stale
      // data and violate the AXI data-stability rule.
      if (s_axi_arready) begin
        s_axi_rvalid <= 1'b1;
        s_axi_rdata  <= csr_rdata;
        s_axi_rresp  <= 2'b00;
      end
      if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
    end
  end
endmodule
