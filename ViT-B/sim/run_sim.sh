#!/bin/bash
# run_sim.sh -- system-level simulation of the deployed ViT-B design: replays the SD-card memory image
#   through the external AXI interfaces of the accelerator (wl_system), with a PS model that performs the K/V
#   re-organization. Compares every layer output and the logits with the integer reference model.
#   Expect: L00..L11 0 mismatches, LOGITS PASS (0), TOTAL CYCLES 5,601,281 (= 28.01 ms at 199.98 MHz).
set -e
V="$(cd "$(dirname "$0")/.." && pwd)"; R=$V/rtl; S=$V/sim
IMG=${IMG:-$S/image/vite_c2_gf.img}; VEC=${VEC:-$S/vectors/vec_deployed_gfold}
D=$S/out/sysimg${TAG:+_$TAG}; rm -rf "$D"; mkdir -p "$D"; cd "$D"
source ${XILINX_VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.1/settings64.sh} >/dev/null 2>&1
#  No -d defines: the deployed configuration is fixed in rtl/vit_wl_params.vh.
xvlog --sv -i $R -i $R/nonlinear \
  $R/system/*.v $R/control/*.v $R/array/*.v $R/nonlinear/*.v $R/memory/*.v \
  $S/tb_system.v > xvlog.log 2>&1 || { echo "XVLOG FAIL"; grep -a ERROR xvlog.log | head; exit 1; }
xelab tb_system -s sysimg --timescale 1ns/1ps > xelab.log 2>&1 || { echo "XELAB FAIL"; grep -a ERROR xelab.log | head; exit 1; }
echo "[$(date '+%m-%d %H:%M:%S')] xsim sysimg starting"
xsim sysimg -R -testplusarg img=$IMG -testplusarg vec=$VEC > xsim_sysimg.log 2>&1
n=$(grep -a -c "cannot be opened" xsim_sysimg.log || true)
echo "[$(date '+%m-%d %H:%M:%S')] done; unreadable vector files: $n"
grep -aE "Y:|VERDICT|TOTAL CYCLES|LOGITS|STICKY" xsim_sysimg.log | tail -18
