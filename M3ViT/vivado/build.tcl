# build.tcl -- builds the complete ZCU102 system of the M3ViT encoder accelerator in a Vivado block design,
#   from the RTL sources to the bitstream and the XSA. Vivado 2024.1, part xczu9eg-ffvb1156-2-e.
#   The shape is the ViT-Tiny one (D 192, 3 heads, DFF 768) with the token count of env M3_TOKENS (default 129).
#
#  Block design "sys"
#    Zynq UltraScale+ PS (ZCU102 board preset)
#      + accel = wl_top_axi, added as a module reference (AXI4-Lite CSR slave and AXI-Stream ports around
#        wl_system)
#      + four AXI DMA engines (dma_w0, dma_w1, dma_cc, dma_kv), every DMA master on its own PS slave port
#      + one SmartConnect for the AXI4-Lite control plane (PS HPM0 -> accelerator CSR and DMA control ports)
#      + proc_sys_reset, and a clk_wiz MMCM for the accelerator clock when ACLK_MMCM is set
#
#  Steps
#    1. Project, RTL sources (the five rtl/ folders), Verilog defines of the model shape and the array shape.
#    2. Block design, port check of wl_top_axi, FREQ_HZ check, address map, validate_bd_design.
#    3. Global synthesis with -keep_equivalent_registers, utilization reports, check of the parameter
#       bindings in the synthesis log, DSP count and cascade check.
#    4. Floorplan: the eight per-WLCU pblocks of xdc/pblock_rows.xdc, re-rooted to the block-design hierarchy
#       and checked on the synthesized netlist. Optional wrapper floorplan (XDC_WRAP) and fixed block RAM and
#       DSP sites (XDC_MACRO).
#    5. Implementation up to route_design (placement, phys_opt, routing).
#    6. Route legality gate from report_route_status. On a legal route: timing, utilization and power reports,
#       then post-route phys_opt, write_bitstream and the XSA (system.xsa, bitstream included).
#
#  Streams (128-bit AXI-Stream) and DMA channels
#     s_w0, s_w1  weight streams. TLAST is accepted and ignored: the weight stream is framed by run length.
#     s_cc        constant/control stream. TLAST is meaningful.
#     m_y         result rows. It drives TLAST, so the S2MM transfer completes.
#     s_kv, m_kv  K/V staging streams (refill in, capture out).
#     The engine has no back-pressure path into the weight front-end beyond the ws_ok headroom gate
#     (WS_HEADROOM = 384 rows). A weight-stream gap during a run latches err_undr (CSR 0x10), and the host
#     checks this bit. rtl/system/wl_system.v and rtl/system/wl_top_axi.v describe the stream formats and
#     the CSR map.
#
#  Environment variables (run_build.sh sets the values of the deployed build)
#     DEIT_MODEL  width preset, s or t (default t = ViT-Tiny widths).
#     M3_TOKENS   token count (default 129).
#     DEIT_RTL    RTL source folder (default: the rtl/ folder of this design).
#     FREQ        accelerator clock request in MHz (default 300).
#     ACLK_MMCM   if set: pl_clk0 is 100 MHz and a clk_wiz MMCM makes FREQ. If not set: pl_clk0 = FREQ.
#     WL_C, WL_R  array shape: WLCU columns and WLCUs per column (default 2 and 4).
#     EXTRA_DEFS  list of extra Verilog defines, appended to the define list.
#     PMACV       value of the define PMACV_W (width of the partial MAC accumulator).
#     NSMX        value of the define SYS_NSMX (softmax parallelism, default 8).
#     KEEPEQ      1 = synthesis with -keep_equivalent_registers (default 1).
#     DMA_BURST   burst size of the DMA engines (default 256).
#     PBLK        0 = no per-WLCU pblocks (default: pblocks on, C=2 only).
#     PINTOP      1 = pblock pb_top holds the wrapper modules in clock-region row Y0 (default 1), 0 = no pb_top.
#     XDC_WRAP    extra floorplan XDC added with the pblocks (xdc/pblock_wrapper.xdc).
#     XDC_MACRO   XDC with fixed block RAM and DSP48E2 sites (xdc/macro_sites.xdc).
#     PLACE_DIR   place_design directive (default Default).
#     ROUTE_DIR   route_design directive (default AggressiveExplore).
#     SYNTH_ONLY  1 = stop after synthesis, the shape checks and the utilization reports.
#     SKIP_BIT    1 = stop after the routed design and its reports, no bitstream and no XSA.
#     JOBS        parallel jobs of the synthesis and implementation runs (default 8).
#     MINMEM_GB   free memory in GB that the script requires at start (default 14).
#
#  Output, in the current directory
#     proj/ (Vivado project), pblk_build.xdc (the re-rooted pblocks), bd_address_map_c.rpt,
#     util_synth_build.rpt, util_hier_build.rpt, util_impl_build.rpt, cong_route_build.rpt,
#     post_route_build.dcp, route_status_build.rpt, timing_route_build.rpt, tpaths_build.rpt,
#     util_route_build.rpt, power_route_build.rpt, system.xsa. The bitstream is in proj/accel_proj.runs/impl_1/.
#
#  Verdict
#     Every verdict line starts with BUILD. The last line is
#         BUILD-DONE legal=<0|1> route_errors=<n> wns=<x>
#     Vivado echoes this script into its log, so filter the echo:
#         grep -v '^#' build.log | grep '^BUILD-DONE'
# ============================================================================

# ---------------------------------------------------------------- settings
#  E = the design folder (the parent of vivado/). The RTL source folders are checked first, so a wrong path
#  stops the script before the project is created.
set E    [file normalize [file join [file dirname [info script]] ..]]
#  Sources = the rtl/ folder of this design (env DEIT_RTL overrides it). M3ViT uses the ViT-Tiny widths
#  (DEIT_MODEL defaults to t) and the token count of env M3_TOKENS (default 129).
set RTLR [file normalize [expr {[info exists ::env(DEIT_RTL)] ? $::env(DEIT_RTL) : "$E/rtl"}]]
set DM   [expr {[info exists ::env(DEIT_MODEL)] ? $::env(DEIT_MODEL) : "t"}]
set MT   [expr {[info exists ::env(M3_TOKENS)] ? $::env(M3_TOKENS) : 129}]
puts "BUILD M3: tokens $MT"
if {$DM eq "s"} {
    set VD 384; set VDA 384; set VH 6; set VDFF 1536; set VPRE VIT_SMALL
} elseif {$DM eq "t"} {
    set VD 192; set VDA 192; set VH 3; set VDFF 768;  set VPRE VIT_TINY
} else { puts "BUILD FATAL: DEIT_MODEL=$DM (need s or t)"; exit 1 }
puts "BUILD DEIT: model=$DM D=$VD D_ATTN=$VDA HEADS=$VH DFF=$VDFF PE_K=768 sources=$RTLR"
foreach d [list $RTLR/system $RTLR/control $RTLR/array $RTLR/nonlinear $RTLR/memory] {
    if {![file isdirectory $d]} { puts "BUILD FATAL: missing source dir $d"; exit 1 }
}

if {[version -short] ne "2024.1"} { puts "BUILD FATAL: Vivado [version -short], need 2024.1"; exit 1 }
set MINMEM [expr {[info exists ::env(MINMEM_GB)] ? $::env(MINMEM_GB) : 14}]
if {[file readable /proc/meminfo]} {
    set fh [open /proc/meminfo r]; set t [read $fh]; close $fh
    regexp {MemAvailable:\s+([0-9]+)} $t -> kb
    puts "BUILD mem available [format %.1f [expr {$kb/1048576.0}]] GB (min $MINMEM)"
    if {$kb/1048576.0 < $MINMEM} { puts "BUILD FATAL: not enough free memory"; exit 1 }
} else {
    puts "BUILD mem check skipped (no /proc/meminfo: Windows host; the launcher checks memory)"
}
set KEEPEQ [expr {[info exists ::env(KEEPEQ)] ? $::env(KEEPEQ) : 1}]
set JOBS   [expr {[info exists ::env(JOBS)]      ? $::env(JOBS)      : 8}]
set PDIR   [expr {[info exists ::env(PLACE_DIR)] ? $::env(PLACE_DIR) : "Default"}]
set RDIR   [expr {[info exists ::env(ROUTE_DIR)] ? $::env(ROUTE_DIR) : "AggressiveExplore"}]
set SKIPB  [expr {[info exists ::env(SKIP_BIT)]  ? $::env(SKIP_BIT)  : 0}]
set FREQM  [expr {[info exists ::env(FREQ)]      ? $::env(FREQ)      : 300}]
#  ACLK_MMCM: the PS PLL does not make every frequency on pl_clk0 (a 285 MHz request silently gives
#  249.975 MHz, and the build is then timed for 250). With ACLK_MMCM set, pl_clk0 is 100 MHz and a clk_wiz
#  MMCM in the PL makes the accelerator clock FREQ (for example 287.5 = 100 x 11.5 / 4). Every aclk,
#  including the PS AXI port clocks, runs on clkw/clk_out1.
set MMCM   [expr {[info exists ::env(ACLK_MMCM)] ? 1 : 0}]

#  Array shape. The defaults (C=2, R=4, B=16) are the deployed shape. WL_C and WL_R are passed as
#  verilog_define overrides of the ifndef-guarded values in rtl/vit_wl_params.vh.
set WLC    [expr {[info exists ::env(WL_C)] ? $::env(WL_C) : 2}]
set WLR    [expr {[info exists ::env(WL_R)] ? $::env(WL_R) : 4}]
set WLB    16
set SHAPE_IS_GOLDEN [expr {($WLR == 4) && ($WLC == 2 || $WLC == 1)}]   ;# C=1 and C=2 (at R=4) are the shapes verified in simulation

puts "BUILD SETTINGS: C=$WLC R=$WLR B=$WLB place=$PDIR route=$RDIR"
puts "BUILD SETTINGS: jobs=$JOBS skip_bit=$SKIPB aclk=${FREQM}MHz mmcm=$MMCM (pl_clk0=[expr {$MMCM ? 100 : $FREQM}]MHz)"
if {!$SHAPE_IS_GOLDEN} {
    puts "=============================================================="
    puts "BUILD WARNING: C=$WLC/R=$WLR is not the tested shape (2/4)."
    puts "  FMW = R*BP and the weight index mapping"
    puts "      (g2 % npl)*R*BP + st2*BP + r2"
    puts "  re-tile, so the existing weight image and test vectors DO NOT APPLY."
    puts "  Regenerate the weights and the test vectors and run the simulation"
    puts "  before any board step."
    puts "=============================================================="
}

#  FREQ_HZ. The PS IOPLL cannot make exactly 300.000000 MHz: a 300 MHz request on PL0 gives 299.970032 MHz,
#  so FREQ_HZ = 299970032. A FREQ_HZ of 300000000 on any interface makes validate_bd_design fail with
#  [BD 41-237] FREQ_HZ mismatch on every associated interface. Two consequences:
#    1. wl_top_axi.v carries no FREQ_HZ in its X_INTERFACE_PARAMETER. The block design propagates the
#       real clock frequency.
#    2. This script never sets FREQ_HZ. It checks the propagated value and stops if it sees the round number.
set FREQ_HZ_BAD    300000000
set FREQ_HZ_EXPECT [expr {($FREQM == 300 && !$MMCM) ? 299970032 : 0}]
if {$FREQ_HZ_EXPECT == 0} {
    puts "BUILD NOTE: FREQ=$FREQM is not 300, so the exact IOPLL FREQ_HZ is"
    puts "  not known a priori; the FREQ_HZ assertion degrades to a report."
}

# ---------------------------------------------------------------- project
create_project accel_proj ./proj -part xczu9eg-ffvb1156-2-e -force
set bp [get_board_parts -quiet *zcu102*]
if {[llength $bp]} {
    set_property board_part [lindex $bp end] [current_project]
    puts "BUILD BOARD PART: [lindex $bp end]"
} else {
    #  The PS board preset needs a board part. Without one apply_bd_automation falls back to a bare PS
    #  configuration, and the DDR/MIO settings are wrong for a boot image. The script warns and continues:
    #  a part-only run still gives synthesis and implementation numbers.
    puts "BUILD WARNING: no zcu102 board part installed; continuing part-only."
    puts "  The PS preset (DDR, MIO, boot mode) will NOT be board-correct;"
    puts "  treat the resulting XSA as unusable for boot."
}

# ---------------------------------------------------------------- sources
#  Sources: every Verilog file of the five rtl/ folders (one module per file), the parameter header
#  vit_wl_params.vh (global include) and the two LayerNorm tables included by wl_ln_tail.v. A BD module
#  reference accepts an included file only if it is a project member, so the headers are added explicitly.
foreach sub {system control array nonlinear memory} {
    add_files [lsort [glob $RTLR/$sub/*.v]]
}
add_files -norecurse $RTLR/vit_wl_params.vh
set_property file_type "Verilog Header" [get_files vit_wl_params.vh]
set_property is_global_include true     [get_files vit_wl_params.vh]
set_property include_dirs [list $RTLR $RTLR/nonlinear] [current_fileset]
foreach vh {ln_sqrt_tab.vh ln_recip_tab.vh} {
    add_files -norecurse $RTLR/nonlinear/$vh
    set_property file_type "Verilog Header" [get_files $vh]
}
puts "BUILD SOURCES: [llength [get_files -filter {FILE_TYPE == Verilog}]] Verilog files from $RTLR"

#  The model shape is set by the verilog_define list below. It overrides the ifndef-guarded defaults of
#  vit_wl_params.vh, so the build does not depend on the header defaults.
#  SYS_NSMX sets the softmax parallelism at this top. It is a define: -generic NSMX=8 has no effect here.
set vdef [list VIT_TOKENS=$MT VIT_D=$VD VIT_D_ATTN=$VDA VIT_HEADS=$VH VIT_DFF=$VDFF VIT_PE_K=768 $VPRE SYS_NSMX=8 DSP_PRIM]
lappend vdef WL_C=$WLC WL_R=$WLR
if {[info exists ::env(EXTRA_DEFS)] && $::env(EXTRA_DEFS) ne ""} { lappend vdef {*}$::env(EXTRA_DEFS); puts "BUILD EXTRA_DEFS: $::env(EXTRA_DEFS)" }
if {[info exists ::env(PMACV)]} {
    lappend vdef PMACV_W=$::env(PMACV)
    puts "BUILD PMACV OVERRIDE: $::env(PMACV) (re-check the envelope bound in"
    puts "  quant/real_model_check.py before trusting any narrowing)"
}
if {[info exists ::env(NSMX)]} {
    #  replace the default SYS_NSMX=8 rather than appending a duplicate
    set vdef [lsearch -all -inline -not $vdef SYS_NSMX=8]
    lappend vdef SYS_NSMX=$::env(NSMX)
    puts "BUILD NSMX OVERRIDE: $::env(NSMX) -- ship only with the matching sim PASS"
}
set_property verilog_define $vdef [current_fileset]
puts "BUILD VERILOG_DEFINE: $vdef"
update_compile_order -fileset sources_1

# ---------------------------------------------------------------- block design
create_bd_design "sys"

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ps]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} $ps

#  HPM0_FPD (32b) = control plane. HP0..HP3 (128b) and HPC0/HPC1 = DMA data plane.
#  GP2/GP3/GP4/GP5 are the CONFIG names of S_AXI_HP0/HP1/HP2/HP3_FPD, GP0/GP1 those of S_AXI_HPC0/HPC1_FPD.
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
    CONFIG.PSU__USE__S_AXI_GP0 {1} \
    CONFIG.PSU__USE__S_AXI_GP1 {1} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP5 {1} \
    CONFIG.PSU__SAXIGP5__DATA_WIDTH {128} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ [expr {$MMCM ? 100 : $FREQM}] \
] $ps

# ---- the accelerator, by module reference to the BD-facing wrapper ----
create_bd_cell -type module -reference wl_top_axi accel
#  A module-reference cell captures the parameter defaults of the module when it is created, and the
#  generated wrapper passes them explicitly. They override the project defines at synthesis. Every top
#  parameter that derives from a define is therefore set on the cell and read back.
set_property -dict [list CONFIG.C $WLC CONFIG.R $WLR CONFIG.BP $WLB \
    CONFIG.MTOK $MT CONFIG.D $VD CONFIG.DFF $VDFF] [get_bd_cells accel]
set acc_c    [get_property CONFIG.C    [get_bd_cells accel]]
set acc_d    [get_property CONFIG.D    [get_bd_cells accel]]
set acc_mtok [get_property CONFIG.MTOK [get_bd_cells accel]]
puts "BUILD ACCEL PARAMS: C=$acc_c R=[get_property CONFIG.R [get_bd_cells accel]] BP=[get_property CONFIG.BP [get_bd_cells accel]] MTOK=$acc_mtok D=$acc_d DFF=[get_property CONFIG.DFF [get_bd_cells accel]]"
if {$acc_c != $WLC || $acc_d != $VD || $acc_mtok != $MT || [get_property CONFIG.DFF [get_bd_cells accel]] != $VDFF} {
    puts "BUILD FATAL: accel cell parameters did not take (C=$acc_c D=$acc_d MTOK=$acc_mtok)."
    exit 1
}

#  Port check. The port list of wl_top_axi is the whole interface between this script and the RTL. A renamed
#  port stops the build here, in seconds, and not after the implementation.
#    AXI4-Lite CSR slave : s_axi   (32-bit AWADDR/ARADDR; the core decodes
#                          only [7:0], so the useful map is 256 B)
#    weight streams      : s_w0, s_w1   (128b, TVALID/TREADY/TDATA/TLAST)
#    const/control       : s_cc         (128b, TLAST meaningful)
#    result stream       : m_y          (128b, drives TLAST)
#    K/V staging streams : s_kv, m_kv   (128b)
#    clock / reset       : aclk, aresetn (ACTIVE_LOW)
set want_intf {s_axi s_w0 s_w1 s_cc m_y m_kv s_kv}
set want_pin  {aclk aresetn}
set missing {}
foreach i $want_intf {
    if {![llength [get_bd_intf_pins -quiet accel/$i]]} { lappend missing "intf:$i" }
}
foreach p $want_pin {
    if {![llength [get_bd_pins -quiet accel/$p]]} { lappend missing "pin:$p" }
}
if {[llength $missing]} {
    puts "=============================================================="
    puts "BUILD FATAL: wl_top_axi does not present the expected ports."
    puts "  missing: $missing"
    puts "  Either a port was renamed or an X_INTERFACE_INFO attribute was"
    puts "  lost, so Vivado did not infer the interface. Fix the RTL (or"
    puts "  this script) -- do NOT hand-wire around it."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    puts "=============================================================="
    exit 1
}
puts "BUILD PORT CONTRACT OK: [concat $want_intf $want_pin]"

# ---- DMA engines ----
#  Simple mode (no scatter-gather), 26-bit length register = 64 MB per transfer, burst size DMA_BURST.
#  One transfer carries a whole weight section, so the PS needs no descriptor ring to keep the stream
#  gapless.
#  TKEEP: the DMA AXIS masters drive TKEEP, wl_top_axi has no TKEEP port. The block design leaves it
#  unconnected (all beats are full 16-byte beats; the engine's framing is header/length based, not strobe
#  based).
set DMAB [expr {[info exists ::env(DMA_BURST)] ? $::env(DMA_BURST) : 256}]
puts "BUILD DMA burst size: $DMAB (run 1 at 256 cost 40 RAMB36 + 6 RAMB18 in the array band)"
proc mk_dma {name want_s2mm} {
    global DMAB
    set c [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma dma_$name]
    set cfg [list \
        CONFIG.c_include_sg {0} \
        CONFIG.c_sg_length_width {26} \
        CONFIG.c_include_mm2s {1} \
        CONFIG.c_include_mm2s_dre {0} \
        CONFIG.c_m_axi_mm2s_data_width {128} \
        CONFIG.c_m_axis_mm2s_tdata_width {128} \
        CONFIG.c_mm2s_burst_size $DMAB \
        CONFIG.c_include_s2mm $want_s2mm ]
    if {$want_s2mm} {
        lappend cfg \
            CONFIG.c_include_s2mm_dre {0} \
            CONFIG.c_m_axi_s2mm_data_width {128} \
            CONFIG.c_s_axis_s2mm_tdata_width {128} \
            CONFIG.c_s2mm_burst_size $DMAB
    }
    set_property -dict $cfg $c
    return $c
}
mk_dma w0 0
mk_dma w1 0
mk_dma cc 1
#  K/V staging DMA. MM2S feeds refills (s_kv), S2MM drains the capture tee (m_kv). 128b data path like
#  every other stream; the 256b<->128b gearboxes are in wl_top_axi.
mk_dma kv 1

#  DMA topology: one PS slave port per DMA master, so no PS slave port has two masters. The weight streams
#  carry most of the data. Their split over HP0 and HP1 keeps the weight stream gapless.
#     dma_w0  MM2S -> accel/s_w0   via S_AXI_HP0_FPD (GP2)
#     dma_w1  MM2S -> accel/s_w1   via S_AXI_HP1_FPD (GP3)
#     dma_cc  MM2S -> accel/s_cc   via S_AXI_HP2_FPD (GP4)
#             S2MM <- accel/m_y    via S_AXI_HP3_FPD (GP5)
#     dma_kv  MM2S -> accel/s_kv   via S_AXI_HPC0_FPD (GP0)
#             S2MM <- accel/m_kv   via S_AXI_HPC1_FPD (GP1)
connect_bd_intf_net [get_bd_intf_pins dma_w0/M_AXIS_MM2S] [get_bd_intf_pins accel/s_w0]
connect_bd_intf_net [get_bd_intf_pins dma_w1/M_AXIS_MM2S] [get_bd_intf_pins accel/s_w1]
connect_bd_intf_net [get_bd_intf_pins dma_cc/M_AXIS_MM2S] [get_bd_intf_pins accel/s_cc]
connect_bd_intf_net [get_bd_intf_pins accel/m_y]          [get_bd_intf_pins dma_cc/S_AXIS_S2MM]
connect_bd_intf_net [get_bd_intf_pins dma_kv/M_AXIS_MM2S] [get_bd_intf_pins accel/s_kv]
connect_bd_intf_net [get_bd_intf_pins accel/m_kv]         [get_bd_intf_pins dma_kv/S_AXIS_S2MM]

# ---- interconnect, clocks, resets: wired explicitly ----
#  No connection automation is used here. The HP-port automation rule cannot be anchored on a DMA master
#  pin, and with Clk {Auto} it can add a clk_wiz whose clk_in1 stays open, which fails validate_bd_design.
#  The design has one clock domain, so there is nothing for a heuristic to decide. Explicit wiring is
#  longer but deterministic.
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_pl0]
if {$MMCM} {
    set clkw [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz clkw]
    #  for a 100 MHz request the PS IOPLL makes 99.990005 MHz (same granularity as in the FREQ_HZ note)
    set_property -dict [list CONFIG.PRIM_IN_FREQ {99.990005} \
        CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $FREQM CONFIG.USE_LOCKED {true} \
        CONFIG.USE_RESET {false} CONFIG.PRIMITIVE {MMCM}] $clkw
    connect_bd_net [get_bd_pins zynq_ps/pl_clk0] [get_bd_pins clkw/clk_in1]
    connect_bd_net [get_bd_pins clkw/locked]     [get_bd_pins rst_pl0/dcm_locked]
    set ACLK_PIN [get_bd_pins clkw/clk_out1]
    puts "BUILD MMCM: clk_wiz requested [get_property CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $clkw] MHz, mult [get_property CONFIG.MMCM_CLKFBOUT_MULT_F $clkw] div [get_property CONFIG.MMCM_CLKOUT0_DIVIDE_F $clkw] -> actual [get_property CONFIG.CLKOUT1_JITTER $clkw] ps jitter"
} else {
    set ACLK_PIN [get_bd_pins zynq_ps/pl_clk0]
}
connect_bd_net $ACLK_PIN [get_bd_pins rst_pl0/slowest_sync_clk]
connect_bd_net [get_bd_pins zynq_ps/pl_resetn0] [get_bd_pins rst_pl0/ext_reset_in]

proc mk_smc {name nsi nmi} {
    set c [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect smc_$name]
    set_property -dict [list CONFIG.NUM_SI $nsi CONFIG.NUM_MI $nmi \
                             CONFIG.NUM_CLKS {1}] $c
    return $c
}

#  control plane: PS HPM0 -> smc_ctrl -> accelerator CSR and the four DMA control ports
mk_smc ctrl 1 5
connect_bd_intf_net [get_bd_intf_pins zynq_ps/M_AXI_HPM0_FPD] [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI] [get_bd_intf_pins accel/s_axi]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M01_AXI] [get_bd_intf_pins dma_w0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M02_AXI] [get_bd_intf_pins dma_w1/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M03_AXI] [get_bd_intf_pins dma_cc/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M04_AXI] [get_bd_intf_pins dma_kv/S_AXI_LITE]

#  data plane: every DMA master connects directly to its own HP or HPC port.
foreach {nm master hp} {
    hp0 dma_w0/M_AXI_MM2S S_AXI_HP0_FPD
    hp1 dma_w1/M_AXI_MM2S S_AXI_HP1_FPD
    hp2 dma_cc/M_AXI_MM2S S_AXI_HP2_FPD
    hp3 dma_cc/M_AXI_S2MM S_AXI_HP3_FPD
    hpc0 dma_kv/M_AXI_MM2S S_AXI_HPC0_FPD
    hpc1 dma_kv/M_AXI_S2MM S_AXI_HPC1_FPD
} {
    #  Direct connection, no SmartConnect. Both sides are AXI4 with 128-bit data on the same ACLK, and
    #  IP Integrator zero-extends the narrower ID of the DMA. This saves the logic of six 1:1 SmartConnects.
    #  If the direct connection is not accepted, validate_bd_design reports it at block-design time.
    connect_bd_intf_net [get_bd_intf_pins $master] [get_bd_intf_pins zynq_ps/$hp]
}
puts "BUILD FP: DMA masters connected directly to the HP/HPC ports (no smc_hp*)"

#  One clock domain: the accelerator clock goes to every aclk pin that exists. The pins are read with
#  -quiet because a disabled feature removes its pin (for example m_axi_s2mm_aclk on an MM2S-only DMA, or
#  the pins of cells that this design does not instantiate). The skipped pins are printed.
set clk_skipped {}
foreach p {
    zynq_ps/maxihpm0_fpd_aclk
    zynq_ps/saxihp0_fpd_aclk zynq_ps/saxihp1_fpd_aclk
    zynq_ps/saxihp2_fpd_aclk zynq_ps/saxihp3_fpd_aclk
    zynq_ps/saxihpc0_fpd_aclk zynq_ps/saxihpc1_fpd_aclk
    accel/aclk
    dma_w0/s_axi_lite_aclk dma_w0/m_axi_mm2s_aclk
    dma_w1/s_axi_lite_aclk dma_w1/m_axi_mm2s_aclk
    dma_cc/s_axi_lite_aclk dma_cc/m_axi_mm2s_aclk dma_cc/m_axi_s2mm_aclk
    dma_kv/s_axi_lite_aclk dma_kv/m_axi_mm2s_aclk dma_kv/m_axi_s2mm_aclk
    smc_ctrl/aclk smc_hp0/aclk smc_hp1/aclk smc_hp2/aclk smc_hp3/aclk
    smc_hpc0/aclk smc_hpc1/aclk
} {
    set pin [get_bd_pins -quiet $p]
    if {[llength $pin]} {
        connect_bd_net $ACLK_PIN $pin
    } else {
        lappend clk_skipped $p
    }
}
#  accel/aclk is not optional. If it were skipped, the engine would be unclocked and the design would
#  still build.
if {[lsearch -exact $clk_skipped accel/aclk] >= 0} {
    puts "BUILD FATAL: accel/aclk absent -- the accelerator would be unclocked."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    exit 1
}
puts "BUILD CLK SKIPPED (absent pins, expected for disabled features): $clk_skipped"

#  resets (active-low peripheral_aresetn from proc_sys_reset)
set rst_skipped {}
foreach p {
    accel/aresetn
    dma_w0/axi_resetn dma_w1/axi_resetn dma_cc/axi_resetn dma_kv/axi_resetn
    smc_ctrl/aresetn smc_hp0/aresetn smc_hp1/aresetn smc_hp2/aresetn smc_hp3/aresetn
    smc_hpc0/aresetn smc_hpc1/aresetn
} {
    set pin [get_bd_pins -quiet $p]
    if {[llength $pin]} {
        connect_bd_net [get_bd_pins rst_pl0/peripheral_aresetn] $pin
    } else {
        lappend rst_skipped $p
    }
}
if {[lsearch -exact $rst_skipped accel/aresetn] >= 0} {
    puts "BUILD FATAL: accel/aresetn absent -- the engine would never reset."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    exit 1
}
puts "BUILD RST SKIPPED (absent pins): $rst_skipped"

# ---- FREQ_HZ check ---------------------------------------------------------
#  Checked before validate_bd_design, so that the message comes from this script and not from [BD 41-237].
set freq_bad 0
foreach i $want_intf {
    set f ""
    catch { set f [get_property -quiet CONFIG.FREQ_HZ [get_bd_intf_pins accel/$i]] }
    if {$f eq ""} {
        puts "BUILD FREQ_HZ accel/$i : (unset -- will be propagated by the BD)"
        continue
    }
    puts "BUILD FREQ_HZ accel/$i : $f"
    if {$f == $FREQ_HZ_BAD} {
        puts "BUILD FATAL: accel/$i carries FREQ_HZ = $FREQ_HZ_BAD."
        incr freq_bad
    } elseif {$FREQ_HZ_EXPECT != 0 && $f != $FREQ_HZ_EXPECT} {
        puts "BUILD WARNING: accel/$i FREQ_HZ = $f, expected $FREQ_HZ_EXPECT"
        puts "  (pl_clk0 at a 300 MHz request is really 299.970032 MHz)."
    }
}
set f_clk ""
catch { set f_clk [get_property -quiet CONFIG.FREQ_HZ [get_bd_pins zynq_ps/pl_clk0]] }
puts "BUILD FREQ_HZ zynq_ps/pl_clk0 : $f_clk"
if {$MMCM} { catch { puts "BUILD FREQ_HZ clkw/clk_out1 (ACLK) : [get_property -quiet CONFIG.FREQ_HZ [get_bd_pins clkw/clk_out1]]" } }
if {$f_clk == $FREQ_HZ_BAD} {
    puts "BUILD FATAL: pl_clk0 reports exactly $FREQ_HZ_BAD; the IOPLL cannot"
    puts "  produce that and every associated interface will mismatch."
    incr freq_bad
}
if {$freq_bad} {
    puts "=============================================================="
    puts "BUILD FATAL: FREQ_HZ = 300000000 found on $freq_bad object(s)."
    puts "  This is the bd3 bug (2026-08-28). pl_clk0 at FREQMHZ=300 is"
    puts "  299.970032 MHz = 299970032 Hz. Do NOT pin 300000000 anywhere:"
    puts "  not in wl_top_axi's X_INTERFACE_PARAMETER, not on a BD pin."
    puts "  Leave FREQ_HZ unset and let the BD propagate the real value."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    puts "=============================================================="
    exit 1
}

# ---- address map, validation ----------------------------------------------
assign_bd_address

#  wl_top_axi presents a 32-bit AWADDR/ARADDR, so Vivado infers ADDR_WIDTH 32 and assign_bd_address gives
#  the CSR slave a 4 GB segment, although the core decodes only addr[7:0]. The design validates with it, so
#  it is not treated as an error. The segments are printed, because a 4 GB aperture in the control map can
#  collide with a master that is added later.
foreach seg [get_bd_addr_segs -quiet -of_objects [get_bd_cells accel]] {
    puts "BUILD ADDR SEG accel: $seg"
}
catch {
    foreach sg [get_bd_addr_segs -quiet] {
        set rng [get_property -quiet range $sg]
        set off [get_property -quiet offset $sg]
        if {$rng ne ""} { puts "BUILD ADDR MAP: $sg offset=$off range=$rng" }
    }
}
#  If assign_bd_address ever fails for lack of address space (a second AXI-Lite master or more peripherals),
#  narrow the CSR aperture of the accelerator: either shrink s_axi_awaddr/araddr to [7:0] in wl_top_axi.v
#  (this matches the real decode) or set the segment range explicitly here.

validate_bd_design
save_bd_design
#  The report is wrapped in catch: a reporting error does not stop a validated block design.
catch { report_bd_address_map -file bd_address_map_c.rpt }

#  Global synthesis of the block design (synth_checkpoint_mode None). In the default Hierarchical mode the
#  accelerator is synthesized in its own out-of-context run, and the MORE OPTIONS of the top run
#  (-keep_equivalent_registers) do not reach that run. The equivalent registers of the accelerator would
#  then be merged.
set_property synth_checkpoint_mode None [get_files sys.bd]
generate_target all [get_files sys.bd]
puts "BUILD SYNTH MODE: global (synth_checkpoint_mode None) -- keep_equivalent_registers applies to the accel"
make_wrapper -files [get_files sys.bd] -top
add_files -norecurse [lindex [glob ./proj/*.gen/sources_1/bd/sys/hdl/sys_wrapper.v] 0]
set_property top sys_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ---------------------------------------------------------------- synthesis
#  Keep the equivalent registers (env KEEPEQ, default 1). The two WLCU columns hold identical feature
#  registers. If synthesis merges them, the DSPs of column 1 are driven from column 0.
set_property -name {STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY} -value rebuilt -objects [get_runs synth_1]
if {$KEEPEQ} {
    set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-keep_equivalent_registers} -objects [get_runs synth_1]
}
puts "BUILD SYNTH OPTIONS: flatten=rebuilt keep_equivalent_registers=$KEEPEQ"
launch_runs synth_1 -jobs $JOBS
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    puts "BUILD FATAL: SYNTH_FAILED (progress [get_property PROGRESS [get_runs synth_1]])"
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    exit 1
}
open_run synth_1 -name synth_1
#  Shape gate: read the elaborated parameter bindings (MTOK, D, D_ATTN, HEADS, DFF) from the synthesis log.
#  The build stops if the value of the selected model is never bound, or if a value of another shape is bound.
set slog [lindex [glob -nocomplain ./proj/*.runs/synth_1/runme.log] 0]
set shape_bad 0
if {$slog eq ""} { puts "BUILD FATAL: synth_1/runme.log not found for the shape gate"; set shape_bad 1 } else {
    set fh [open $slog r]; set stxt [read $fh]; close $fh
    foreach {pn want bad} [list MTOK $MT {126 197} D $VD {768 1024} D_ATTN $VDA {768} HEADS $VH {12} DFF $VDFF {3072 2048}] {
        set vals {}
        foreach {m v} [regexp -all -inline "Parameter $pn bound to: (\\d+)" $stxt] { if {[lsearch $vals $v] < 0} { lappend vals $v } }
        puts "BUILD SHAPE $pn bound to: [lsort -integer $vals] (want $want)"
        if {[lsearch $vals $want] < 0} { puts "BUILD FATAL: $pn=$want never bound"; set shape_bad 1 }
        foreach b $bad { if {[lsearch $vals $b] >= 0} { puts "BUILD FATAL: $pn bound to $b (wrong shape)"; set shape_bad 1 } }
    }
}
if {$shape_bad} { puts "BUILD-DONE legal=0 route_errors=-1 wns=NA reason=deit_shape"; exit 1 }
report_utilization               -file util_synth_build.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file util_hier_build.rpt

#  Shape check on the synthesized netlist. The defines set the shape, so the script counts the result and
#  does not rely on the property alone. The array holds C*R*B*B DSP48E2 cells under u_eng/u_grid.
set n_dsp [llength [get_cells -quiet -hier -filter {REF_NAME =~ DSP48E2*}]]
set exp_grid [expr {$WLC * $WLR * $WLB * $WLB}]
#  The build stops if the array count differs, if the number of PCOUT->PCIN cascade links is not 7/8 of
#  the array count, or if the replicated weight registers (wq0_g, wq1_g) were removed. The total DSP count
#  is printed and only warned about (the block design adds no DSP).
set n_grid [llength [get_cells -quiet -hier -filter {REF_NAME == DSP48E2 && NAME =~ *u_eng/u_grid/*}]]
set n_casc 0
foreach pp [get_pins -quiet -of [get_cells -quiet -hier -filter {REF_NAME == DSP48E2 && NAME =~ *u_eng/u_grid/*}] -filter {REF_PIN_NAME == "PCIN[0]"}] {
    set drv [get_pins -quiet -leaf -of [get_nets -quiet -of $pp] -filter {DIRECTION == OUT}]
    if {[llength $drv] == 1 && [get_property REF_PIN_NAME $drv] eq "PCOUT\[0\]"} { incr n_casc }
}
set n_g0 [llength [get_cells -quiet -hier -filter {NAME =~ *u_wlcu/wq0_g_reg* && IS_PRIMITIVE}]]
set n_g1 [llength [get_cells -quiet -hier -filter {NAME =~ *u_wlcu/wq1_g_reg* && IS_PRIMITIVE}]]
puts "BUILD SYNTH DSP: total $n_dsp / 2520  array $n_grid (expected $exp_grid)  cascade links $n_casc (expected [expr {$exp_grid*7/8}])  WREP copies wq0_g=$n_g0 wq1_g=$n_g1"
if {$n_grid != $exp_grid} {
    puts "BUILD FATAL: array DSP=$n_grid, expected $exp_grid -- wrong shape or defines, aborting."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA reason=wrong_shape"
    exit 1
}
if {$n_casc != $exp_grid*7/8} { puts "BUILD FATAL: cascade links $n_casc, not the cascade array."; puts "BUILD-DONE legal=0 route_errors=-1 wns=NA reason=no_cascade"; exit 1 }
if {$n_g0 == 0 || $n_g1 == 0} { puts "BUILD FATAL: WREP weight copies were removed."; puts "BUILD-DONE legal=0 route_errors=-1 wns=NA reason=no_wrep"; exit 1 }
if {abs($n_dsp - 2374) > 30 && $WLC == 2} { puts "BUILD WARNING: total DSP $n_dsp is not the expected count -- check util_hier_build.rpt" }
#  SYNTH_ONLY=1: stop here and print the DSP48E2, RAMB36 and RAMB18 counts of the synthesized design.
if {[info exists ::env(SYNTH_ONLY)] && $::env(SYNTH_ONLY) eq "1"} {
    set ub [llength [get_cells -quiet -hier -filter {REF_NAME =~ RAMB36*}]]
    set uh [llength [get_cells -quiet -hier -filter {REF_NAME =~ RAMB18*}]]
    puts "BUILD SYNTH: DSP48E2 $n_dsp  RAMB36 $ub  RAMB18 $uh  (reports util_synth_build.rpt, util_hier_build.rpt)"
    puts "BUILD-DONE synth_only=1"
    exit 0
}

#  Pblock check before the implementation. A pblock that matches no cell constrains nothing and raises no
#  error. The floorplan is xdc/pblock_rows.xdc (8 per-WLCU clock-region pblocks, written with cell names
#  that start at u_grid/...). The block-design hierarchy prefix is detected on the synthesized netlist
#  (the one WLCU cell whose name ends in G_COL[0].WL.u_col/G_ST[0].u_wlcu), the file is re-rooted to it,
#  and every pblock is checked to hold exactly one WLCU with 256 DSPs.
set USE_PBLK  [expr {![info exists ::env(PBLK)] || $::env(PBLK) ne "0"}]
set PBLK_FILE ""
if {$USE_PBLK} {
    set PBLK_SRC $E/vivado/xdc/pblock_rows.xdc
    if {![file exists $PBLK_SRC]} { puts "BUILD FATAL: $PBLK_SRC missing"; puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"; exit 1 }
    if {$WLC != 2} { puts "BUILD FATAL: the floorplan is for C=2 (8 WLCUs); C=$WLC. Drop PBLK=0 or write a floorplan."; puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"; exit 1 }
    set tail "G_COL\[0\].WL.u_col/G_ST\[0\].u_wlcu"
    set g00 {}
    foreach c [get_cells -quiet -hier -filter {REF_NAME =~ *wlcu*}] {   ;# the REF_NAME carries a block-design prefix and a suffix (sys_accel_0_..._NNN), hence the wildcards
        set nm [get_property NAME $c]
        if {[string first $tail $nm] == [expr {[string length $nm] - [string length $tail]}]} { lappend g00 $nm }
    }
    if {[llength $g00] != 1} {
        puts "BUILD FATAL: expected exactly one cell ending in $tail, found [llength $g00]: $g00"
        puts "BUILD-DONE legal=0 route_errors=-1 wns=NA reason=pblock_prefix"
        exit 1
    }
    set gpos [string first "u_grid/" [lindex $g00 0]]
    set PREFIX [string range [lindex $g00 0] 0 [expr {$gpos + 6}]]
    puts "BUILD PBLOCK PREFIX detected: $PREFIX"
    set fh [open $PBLK_SRC r]; set px [read $fh]; close $fh
    set px [string map [list "u_grid/" $PREFIX] $px]
    #  CORE = the instance that holds u_seq (the part of the cell name before /u_seq/u_eng/u_grid/).
    set spos [string first "/u_seq/u_eng/u_grid/" [lindex $g00 0]]
    set CORE [string range [lindex $g00 0] 0 [expr {$spos - 1}]]
    puts "BUILD CORE instance: $CORE"
    #  PINTOP=1 (default): pblock pb_top puts every direct child of the CORE instance except u_seq in
    #  clock-region row Y0, X1..X3, so the weight stream enters the array from below.
    #  PINTOP=0: no pb_top. The wrapper modules are placed freely (used together with XDC_WRAP).
    set PINTOP [expr {[info exists ::env(PINTOP)] ? $::env(PINTOP) : 1}]
    if {$PINTOP} {
    append px "\ncreate_pblock pb_top\nadd_cells_to_pblock pb_top \[get_cells $CORE/* -filter {NAME !~ */u_seq}\]\nresize_pblock pb_top -add {CLOCKREGION_X1Y0:CLOCKREGION_X3Y0}\n"
    }
    puts "BUILD PINTOP=$PINTOP"
    set PBLK_FILE [file normalize ./pblk_build.xdc]
    set fh [open $PBLK_FILE w]; puts $fh $px; close $fh
    read_xdc -unmanaged $PBLK_FILE
    set probe_bad 0
    foreach pb [lsort [get_pblocks -filter {NAME =~ pb_c*}]] {
        set cc [get_cells -quiet -of $pb]
        set d [expr {[llength $cc] ? [llength [get_cells -quiet -hier -filter "REF_NAME == DSP48E2 && NAME =~ [get_property NAME [lindex $cc 0]]/*"]] : 0}]
        puts "BUILD PBLOCK PROBE $pb: cells=[llength $cc] DSPinside=$d grid=[get_property GRID_RANGES $pb]"
        if {[llength $cc] != 1 || $d != 256} { incr probe_bad }
    }
    if {$PINTOP} {
        set ntop [llength [get_cells -quiet -of [get_pblocks pb_top]]]
        puts "BUILD PBLOCK PROBE pb_top: cells=$ntop (expect ~15-20 wrapper children; 0 = pin failed)"
        if {$ntop == 0} { incr probe_bad }
    }
    if {[llength [get_pblocks -filter {NAME =~ pb_c*}]] != 8 || $probe_bad} {
        puts "BUILD FATAL: [llength [get_pblocks]] pblocks, $probe_bad bad -- floorplan does not apply to this netlist."
        puts "BUILD-DONE legal=0 route_errors=-1 wns=NA reason=pblock_probe"
        exit 1
    }
    puts "BUILD PBLOCK PROBE: all 8 pblocks hold one 256-DSP WLCU -- $PBLK_FILE applicable"
}
puts "BUILD SYNTH_DONE"
close_design

# ---------------------------------------------------------------- impl setup
#  Placer directive PLACE_DIR, phys_opt AggressiveExplore, router directive ROUTE_DIR.
set_property -name {STEPS.PLACE_DESIGN.ARGS.DIRECTIVE} -value $PDIR \
    -objects [get_runs impl_1]
set_property -name {STEPS.PHYS_OPT_DESIGN.IS_ENABLED} -value true \
    -objects [get_runs impl_1]
set_property -name {STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE} -value AggressiveExplore \
    -objects [get_runs impl_1]
set_property -name {STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE} -value $RDIR \
    -objects [get_runs impl_1]
#  Post-route phys_opt AggressiveExplore is enabled. It changes nothing when timing is already met.
set_property -name {STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED} -value true \
    -objects [get_runs impl_1]
set_property -name {STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE} -value AggressiveExplore \
    -objects [get_runs impl_1]
puts "BUILD IMPL: place=$PDIR phys_opt=AggressiveExplore route=$RDIR post_route_phys_opt=AggressiveExplore jobs=$JOBS"
if {$USE_PBLK} {
    add_files -fileset constrs_1 -norecurse $PBLK_FILE
    puts "BUILD PBLOCK CONSTRAINTS: $PBLK_FILE added to constrs_1"
if {[info exists ::env(XDC_WRAP)] && [file exists $::env(XDC_WRAP)]} {
    add_files -fileset constrs_1 -norecurse $::env(XDC_WRAP)
    puts "BUILD FP WRAP PBLOCK: $::env(XDC_WRAP) added to constrs_1"
}
}
#  Optional: fixed block RAM and DSP48E2 sites (env XDC_MACRO, xdc/macro_sites.xdc).
#  UG1292: reuse the DSP and block RAM placement of a run that closed timing.
if {[info exists ::env(XDC_MACRO)] && [file exists $::env(XDC_MACRO)]} {
    add_files -fileset constrs_1 -norecurse $::env(XDC_MACRO)
    set_property used_in_synthesis false [get_files $::env(XDC_MACRO)]
    puts "BUILD MACRO SITES: $::env(XDC_MACRO) added to constrs_1"
}

#  The implementation stops at route_design. The legality gate below runs on the routed design, and
#  write_bitstream is a second launch that happens only on a legal route. No bitstream and no timing
#  number comes from a design that is not confirmed legally routed.
launch_runs impl_1 -to_step route_design -jobs $JOBS   ;# "post_route_phys_opt_design" is not a valid -to_step name in Vivado 2024.1; post-route phys_opt runs in the write_bitstream launch
#  catch: wait_on_run throws when the run fails, and that would skip the failure reports below. The error
#  checkpoint and runme.log are copied out of the project directory here, because the next
#  create_project -force deletes that directory.
catch { wait_on_run impl_1 }
foreach f [glob -nocomplain ./proj/accel_proj.runs/impl_1/*routed_error.dcp \
                            ./proj/accel_proj.runs/impl_1/runme.log] {
    catch { file copy -force $f ./[file rootname [file tail $f]]_saved[file extension $f] }
}
set prog [get_property PROGRESS [get_runs impl_1]]
set routed_dcp [glob -nocomplain ./proj/accel_proj.runs/impl_1/*_routed.dcp]
puts "BUILD run progress=$prog routed_dcp=[llength $routed_dcp]  (-to_step route_design reports 83% when complete)"
if {$prog != "100%" && ![llength $routed_dcp]} {
    puts "BUILD IMPL_INCOMPLETE progress=$prog"
    #  A failed route is diagnostic data. Write the reports that are still possible.
    catch {
        open_run impl_1
        report_utilization    -file util_impl_build.rpt
        report_timing_summary -file timing_impl_build.rpt
        catch { report_design_analysis -congestion -file cong_impl_build.rpt }
        write_checkpoint -force post_impl_FAILED.dcp
    }
    puts "BUILD IMPL FAILED -- no legality verdict possible."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    exit 1
}

#  After launch_runs -to_step route_design, open_run impl_1 can fail in the same session ("Run impl_1 has
#  not been launched"). The routed checkpoint is opened in that case.
if {[catch {open_run impl_1} orm]} { puts "BUILD open_run failed ($orm) -> open_checkpoint [lindex $routed_dcp 0]"; open_checkpoint [lindex $routed_dcp 0] }
report_utilization -file util_impl_build.rpt
catch { report_design_analysis -congestion -file cong_route_build.rpt }
write_checkpoint -force post_route_build.dcp
if {[info exists ::env(XDC_MACRO)] && [file exists $::env(XDC_MACRO)]} {
    set mflt {REF_NAME == RAMB36E2 || REF_NAME == RAMB18E2 || REF_NAME == DSP48E2}
    set nall [llength [get_cells -quiet -hier -filter $mflt]]
    set nfix [llength [get_cells -quiet -hier -filter "IS_LOC_FIXED == 1 && ($mflt)"]]
    puts "BUILD MACRO SITES: $nfix of $nall block RAM and DSP48E2 cells at the sites of the file"
}

#  Pblock check on the implemented design: the build stops if there is no pblock or an empty pblock.
if {$USE_PBLK} {
    set empty_pb {}
    foreach pb [get_pblocks -quiet] {
        set n [llength [get_cells -quiet -of_objects $pb]]
        puts "BUILD PBLOCK $pb: $n cells"
        if {$n == 0} { lappend empty_pb $pb }
    }
    if {![llength [get_pblocks -quiet]]} {
        puts "BUILD FATAL: PBLK was requested but the implemented design has"
        puts "  NO pblocks at all -- $PBLK_FILE was not applied."
        puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
        exit 1
    }
    if {[llength $empty_pb]} {
        puts "=============================================================="
        puts "BUILD FATAL: empty pblock(s): $empty_pb"
        puts "  The floorplan constrained nothing. This run's placement is"
        puts "  NOT the floorplan you asked for; any conclusion drawn from"
        puts "  it about the pblock is void."
        puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
        puts "=============================================================="
        exit 1
    }
}

# ---------------------------------------------------------------- LEGALITY GATE
#  The summary line of report_route_status ("nets with routing errors") is the authoritative count. The
#  get_nets ROUTE_STATUS filters undercount, because CONFLICTS is only one of several not-routed status
#  values. The filter counts are still printed for comparison.
report_route_status -file route_status_build.rpt
set n_conf [llength [get_nets -quiet -filter {ROUTE_STATUS == CONFLICTS}]]
set n_unr  [llength [get_nets -quiet -filter {ROUTE_STATUS == UNROUTED}]]
set n_part [llength [get_nets -quiet -filter {ROUTE_STATUS == PARTIAL}]]
puts "BUILD get_nets COUNT (NOT authoritative): conflicts=$n_conf unrouted=$n_unr partial=$n_part"

set n_err -1
if {[catch {
        set fh [open route_status_build.rpt r]
        set rpt [read $fh]
        close $fh
    } emsg]} {
    puts "BUILD FATAL: cannot read route_status_build.rpt ($emsg) -- without the"
    puts "  report there is NO authoritative legality number, and the"
    puts "  get_nets filters are known to undercount 37x. Refusing to guess."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    exit 1
}
set found_line 0
foreach ln [split $rpt \n] {
    if {[regexp {nets with routing errors[\. ]*:\s*([0-9]+)} $ln -> v]} {
        set n_err $v
        set found_line 1
    }
}
if {!$found_line} {
    puts "BUILD FATAL: route_status_build.rpt has no 'nets with routing errors'"
    puts "  line. The report format changed, or the report is empty. Do NOT"
    puts "  fall back to get_nets -- fix the parse."
    puts "BUILD-DONE legal=0 route_errors=-1 wns=NA"
    exit 1
}
puts "BUILD ROUTE ERRORS (authoritative, parsed from report): $n_err"
if {$n_err != $n_conf} {
    puts "BUILD NOTE: get_nets undercounted by [expr {$n_err - $n_conf}] nets"
    puts "  -- trust the report number, not the filter (the c7 lesson)."
}

set legal [expr {($n_err == 0) && ($n_conf == 0) && ($n_unr == 0) && ($n_part == 0)}]
set wns NA

if {!$legal} {
    report_utilization -file util_route_build.rpt
    write_checkpoint -force route_ILLEGAL.dcp
    puts "=============================================================="
    puts "BUILD ILLEGAL ROUTE -- NO BITSTREAM, NO TIMING NUMBER."
    puts "  route_errors=$n_err. A WNS of this design is meaningless;"
    puts "  it is deliberately not computed or printed."
    puts "  NEXT: try PBLK=grid, or a lower clock via FREQ=<MHz>."
    puts "=============================================================="
} else {
    report_timing_summary -delay_type max -file timing_route_build.rpt
    report_timing -max_paths 12 -nworst 12 -sort_by group -file tpaths_build.rpt
    report_utilization -file util_route_build.rpt
    catch { report_power -file power_route_build.rpt }
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
    set per [expr {1000.0/$FREQM}]
    puts "=============================================================="
    puts "BUILD ROUTES LEGALLY (0 routing errors). Timing is now meaningful."
    puts "BUILD ROUTE RESULT: WNS=$wns  Fmax=[format %.1f [expr {1000.0/($per-$wns)}]] MHz"
    puts "  (Fmax here is PLACEMENT-DEPENDENT; it is this run's number, not"
    puts "   a property of the design.)"
    if {$wns < 0} {
        puts "BUILD NOTE: legal but negative slack at ${FREQM} MHz. The"
        puts "  bitstream below is functional only at the Fmax above."
        puts "  Close timing before quoting a latency."
    }
    if {!$SHAPE_IS_GOLDEN} {
        puts "BUILD NOTE: shape C=$WLC/R=$WLR -- routable, not tested functionally."
    }
    puts "=============================================================="

    if {!$SKIPB} {
        close_design
        #  Second launch, resuming the same run from route_design. It is wrapped in catch: if Vivado
        #  refuses to relaunch the run, the script prints a warning and still reaches the verdict line.
        set bit_launched 1
        if {[catch {launch_runs impl_1 -to_step write_bitstream -jobs $JOBS} lmsg]} {
            set bit_launched 0
            puts "BUILD WARNING: could not launch write_bitstream: $lmsg"
            puts "  The route is legal and post_route_build.dcp is on disk;"
            puts "  generate the bitstream from it, e.g."
            puts "    open_checkpoint post_route_build.dcp; write_bitstream sys.bit"
        }
        if {$bit_launched} { catch { wait_on_run impl_1 } }
        set bprog [get_property PROGRESS [get_runs impl_1]]
        if {!$bit_launched || $bprog != "100%"} {
            puts "BUILD WARNING: write_bitstream run incomplete (progress=$bprog)"
            puts "  The route is legal; only bitstream generation failed."
            puts "  Check ./proj/accel_proj.runs/impl_1/runme.log"
        } else {
            open_run impl_1
            #  XSA for Vitis / BOOT.BIN. -fixed -include_bit = a fixed
            #  platform with the bitstream embedded.
            if {[catch { write_hw_platform -fixed -include_bit -force system.xsa } xmsg]} {
                puts "BUILD WARNING: write_hw_platform failed: $xmsg"
            } else {
                puts "BUILD XSA: system.xsa"
            }
            #  The glob is wrapped in catch: a reporting error does not make a finished build look failed.
            if {[catch {glob ./proj/accel_proj.runs/impl_1/*.bit} bits]} {
                puts "BUILD BITSTREAM: (written; glob missed - look in"
                puts "  ./proj/accel_proj.runs/impl_1/)"
            } else {
                puts "BUILD BITSTREAM: $bits"
            }
        }
    } else {
        puts "BUILD SKIP_BIT=1: legal route, bitstream NOT generated."
    }
}

# ---------------------------------------------------------------- verdict
#  One line with a stable prefix, printed last. Vivado echoes this script into the log, so match it with
#      grep -v '^#' <log> | grep '^BUILD-DONE'
puts "BUILD-DONE legal=$legal route_errors=$n_err wns=$wns"
exit
