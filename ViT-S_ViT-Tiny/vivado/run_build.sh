#!/bin/bash
# run_build.sh s|t [FREQ] -- complete system (PS + DMAs + accelerator) synthesis, implementation and bitstream of the
#   ViT-S (s) or ViT-Tiny (t) design:
#   C=2 array, MMCM accelerator clock FREQ (200 -> 199.98 MHz), per-WLCU pblocks + wrapper floorplan
#   (xdc/pblock_rows.xdc, xdc/pblock_wrapper.xdc), placer ExtraTimingOpt, router AlternateCLBRouting, DMA burst 64,
#   8 jobs.
#   Result of the deployed builds: DSP 2,182 (ViT-S) / 2,188 (ViT-Tiny), timing closed at 200 MHz.
#   Verdict lines start with BUILD; the last one is "BUILD-DONE legal=... wns=...". Output: vivado/out/bd_<s|t>_f<FREQ>/
set -e
M=${1:?usage: run_build.sh s|t [FREQ]}
V="$(cd "$(dirname "$0")/.." && pwd)"
source ${XILINX_VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.1/settings64.sh} >/dev/null 2>&1
export DEIT_MODEL=$M WL_C=2 PBLK=1 FREQ=${2:-200} ACLK_MMCM=1 PLACE_DIR=ExtraTimingOpt ROUTE_DIR=AlternateCLBRouting \
       EXTRA_DEFS="WL_WREP=1 WL_WCHAIN SMX_TABLE LN_GFOLD LN16 RES16" JOBS=${JOBS:-8} DMA_BURST=64 PINTOP=0 \
       XDC_WRAP=$V/vivado/xdc/pblock_wrapper.xdc
#   XDC_MACRO: the block RAM and DSP sites of the deployed build (UG1292: reuse the macro placement of a
#   run that closed timing). Run with XDC_MACRO= (empty) to let the placer choose the sites.
MN=$([ "$M" = s ] && echo ViT-S || echo ViT-Tiny)
export XDC_MACRO=${XDC_MACRO-$V/vivado/xdc/macro_sites_$MN.xdc}
D=$V/vivado/out/bd_${M}_f${FREQ}; mkdir -p "$D"; cd "$D"
echo "[$(date '+%m-%d %H:%M')] build start: model=$M FREQ=$FREQ JOBS=$JOBS"
vivado -mode batch -nojournal -log build.log -source "$V/vivado/build.tcl" > build_stdout.txt 2>&1 || true
grep -a '^BUILD' build.log | grep -v "ADDR MAP" | tail -20
