#!/bin/bash
# run_chain.sh CONFIG -- 12-layer encoder chain simulation of the deployed ViT-B design (engine without the AXI
#   wrapper; RTL ../rtl with the deployed configuration fixed in rtl/vit_wl_params.vh; Vivado 2024.1 xsim).
#   CONFIG (all with the board settings; the extra defines only change the test bench or the run length):
#     deployed       continuous weight stream                                             expect 5,528,098 cycles
#     deployed_gaps  pauses injected into the weight stream (WS_GAPS, test bench only); the weight admission
#                    control keeps every layer bit-exact
#     trace_L00      layer 0 with the patch embedding, per-stage cycle trace (Table III)
#     trace_L11      layer 11 with the final LayerNorm and the classifier (Table III)
#   Pass = "Y: 0 mismatches" for every layer + the TOTAL CYCLES line. Output: sim/out/chain_<CONFIG>/
set -e
CFG=${1:?usage: run_chain.sh deployed|deployed_gaps|trace_L00|trace_L11}
V="$(cd "$(dirname "$0")/.." && pwd)"; R=$V/rtl; X=$V/sim
PLUS=""
case $CFG in
  deployed)      DEFS="" ;;
  deployed_gaps) DEFS="-d WS_GAPS" ;;
  trace_L00)     DEFS="-d STAGE_TRACE -d LAYER_START=0 -d LAYER_COUNT=1";  PLUS="-testplusarg front" ;;
  trace_L11)     DEFS="-d STAGE_TRACE -d LAYER_START=11 -d LAYER_COUNT=1"; PLUS="-testplusarg back" ;;
  *) echo "unknown CONFIG $CFG"; exit 1 ;;
esac
VEC=$V/sim/vectors/vec_deployed_gfold
D=$X/out/chain_$CFG; rm -rf "$D"; mkdir -p "$D"; cd "$D"
ln -sfn "$VEC" rtl_vec_c
source ${XILINX_VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.1/settings64.sh} >/dev/null 2>&1
xvlog --sv $DEFS -i $R -i $R/nonlinear \
  $R/system/*.v $R/control/*.v $R/array/*.v $R/nonlinear/*.v $R/memory/*.v \
  $X/tb_engine_chain.v > xvlog.log 2>&1 || { echo "XVLOG FAIL"; grep -a ERROR xvlog.log | head; exit 1; }
xelab tb_engine_chain -s chain --timescale 1ns/1ps > xelab.log 2>&1 || { echo "XELAB FAIL"; grep -a ERROR xelab.log | head; exit 1; }
echo "[$(date '+%m-%d %H:%M:%S')] xsim chain $CFG starting"
xsim chain -R $PLUS > xsim_chain.log 2>&1
n=$(grep -a -c "cannot be opened" xsim_chain.log || true)
echo "[$(date '+%m-%d %H:%M:%S')] done; unreadable vector files: $n"
grep -aE "Y:|VERDICT|TOTAL CYCLES" xsim_chain.log | tail -16
