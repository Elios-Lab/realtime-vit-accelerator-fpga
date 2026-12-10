#!/bin/bash
# run_sim.sh -- system-level simulation of the M3ViT encoder bitstream design: accelerator + system wrapper, fed the
#   SD-card memory image, with a model of the PS program including the mixture-of-experts steps (gate, top-2 expert
#   choice, per-expert calls, score-weighted combine).
#   Expect: L00..L11 PASS (x 0, MoE checks 0), SYS_IMG_M3 PASS, TOTAL CYCLES 1184867 (5.92 ms at 199.98 MHz; the PS
#   steps take zero time in this model, the board adds their real time).
#   No -d defines: the board configuration and the M3ViT shape are fixed in rtl/vit_wl_params.vh.
#   Output: sim/out/sysimg/
set -e
V="$(cd "$(dirname "$0")/.." && pwd)"; R=$V/rtl; S=$V/sim
VEC=${VEC:-$S/vectors/vec_m3}; IMG=${IMG:-$S/image/m3_c2.img}
D=$S/out/sysimg; rm -rf "$D"; mkdir -p "$D"; cd "$D"
source ${XILINX_VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.1/settings64.sh} >/dev/null 2>&1
xvlog --sv -i $R -i $R/nonlinear \
  $R/system/*.v $R/control/*.v $R/array/*.v $R/nonlinear/*.v $R/memory/*.v \
  $S/tb_system.v > xvlog.log 2>&1 || { echo "XVLOG FAIL"; grep -a ERROR xvlog.log | head; exit 1; }
xelab tb_system -s sysimg --timescale 1ns/1ps > xelab.log 2>&1 || { echo "XELAB FAIL"; grep -a ERROR xelab.log | head; exit 1; }
echo "[$(date '+%m-%d %H:%M:%S')] xsim sysimg m3 starting"
xsim sysimg -R -testplusarg img=$IMG -testplusarg vec=$VEC > xsim_sysimg.log 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] done; unreadable vector files: $(grep -a -c 'cannot be opened' xsim_sysimg.log || true)"
grep -aE "VERDICT|L[0-9]{2}: |TOTAL CYCLES" xsim_sysimg.log | tail -16
