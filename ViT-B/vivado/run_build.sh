#!/bin/bash
# run_build.sh [FREQ] -- complete system (PS + DMAs + accelerator) synthesis, implementation and bitstream of the
#   deployed ViT-B design:
#   C=2 array, MMCM accelerator clock FREQ (200 -> 199.98 MHz), per-WLCU pblocks + wrapper floorplan
#   (xdc/pblock_rows.xdc, xdc/pblock_wrapper.xdc), placer ExtraTimingOpt, router AlternateCLBRouting, DMA burst 64,
#   8 jobs.
#   Result of the deployed build: 0 route errors, WNS +0.025 ns, WHS +0.010 ns; DSP 2,182, BRAM tiles 391,
#   LUT 106,403, FF 121,644.
#   Verdict lines start with BUILD; the last one is "BUILD-DONE legal=... wns=...". Output: vivado/out/bd_f<FREQ>/
set -e
V="$(cd "$(dirname "$0")/.." && pwd)"
source ${XILINX_VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.1/settings64.sh} >/dev/null 2>&1
export WL_C=2 PBLK=1 FREQ=${1:-200} ACLK_MMCM=1 PLACE_DIR=ExtraTimingOpt ROUTE_DIR=AlternateCLBRouting \
       EXTRA_DEFS="WL_WREP=1 WL_WCHAIN SMX_TABLE LN_GFOLD LN16 RES16" JOBS=${JOBS:-8} DMA_BURST=64 PINTOP=0 \
       XDC_WRAP=$V/vivado/xdc/pblock_wrapper.xdc
#   XDC_MACRO: the block RAM and DSP sites of the deployed build (UG1292: reuse the macro placement of a
#   run that closed timing). Run with XDC_MACRO= (empty) to let the placer choose the sites.
export XDC_MACRO=${XDC_MACRO-$V/vivado/xdc/macro_sites.xdc}
D=$V/vivado/out/bd_f${FREQ}; mkdir -p "$D"; cd "$D"
echo "[$(date '+%m-%d %H:%M')] build start: FREQ=$FREQ JOBS=$JOBS EXTRA_DEFS=$EXTRA_DEFS"
vivado -mode batch -nojournal -log build.log -source "$V/vivado/build.tcl" > build_stdout.txt 2>&1 || true
grep -a '^BUILD' build.log | grep -v "ADDR MAP" | tail -20
