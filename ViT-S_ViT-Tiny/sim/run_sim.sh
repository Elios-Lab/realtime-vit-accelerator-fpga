#!/bin/bash
# run_sim.sh s|t -- system-level simulation of the ViT-S (s) or ViT-Tiny (t) bitstream design: accelerator +
#   system wrapper, fed the SD-card memory image through the external AXI interfaces, with a model of the PS program.
#   Expect: L00..L11 0 mismatches, LOGITS PASS (0),
#     ViT-S    TOTAL CYCLES 1796969  (8.99 ms at 199.98 MHz)
#     ViT-Tiny TOTAL CYCLES  660697  (3.30 ms at 199.98 MHz)
#   The only define is the model choice (VIT_SMALL / VIT_TINY); the board configuration is fixed in
#   rtl/vit_wl_params.vh. Output: sim/out/sysimg_<s|t>/
set -e
MODEL=${1:?usage: run_sim.sh s|t}
case $MODEL in s) PRE="-d VIT_SMALL" ;; t) PRE="-d VIT_TINY" ;; *) echo "model must be s or t"; exit 1 ;; esac
V="$(cd "$(dirname "$0")/.." && pwd)"; R=$V/rtl; S=$V/sim
VEC=${VEC:-$S/vectors/vec_vit${MODEL}_gf}; IMG=${IMG:-$S/image/vit${MODEL}_c2.img}
D=$S/out/sysimg_$MODEL; rm -rf "$D"; mkdir -p "$D"; cd "$D"
source ${XILINX_VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.1/settings64.sh} >/dev/null 2>&1
xvlog --sv $PRE -i $R -i $R/nonlinear \
  $R/system/*.v $R/control/*.v $R/array/*.v $R/nonlinear/*.v $R/memory/*.v \
  $S/tb_system.v > xvlog.log 2>&1 || { echo "XVLOG FAIL"; grep -a ERROR xvlog.log | head; exit 1; }
xelab tb_system -s sysimg --timescale 1ns/1ps > xelab.log 2>&1 || { echo "XELAB FAIL"; grep -a ERROR xelab.log | head; exit 1; }
echo "[$(date '+%m-%d %H:%M:%S')] xsim sysimg $MODEL starting"
xsim sysimg -R -testplusarg img=$IMG -testplusarg vec=$VEC > xsim_sysimg.log 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] done; unreadable vector files: $(grep -a -c 'cannot be opened' xsim_sysimg.log || true)"
grep -aE "VERDICT|L[0-9]{2}: |LOGITS|TOTAL CYCLES" xsim_sysimg.log | tail -16
