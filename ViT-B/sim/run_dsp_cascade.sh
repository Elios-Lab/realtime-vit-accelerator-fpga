#!/bin/bash
# run_dsp_cascade.sh -- unit test of the eight-DSP cascade PE (Sec. III-D): DSP48E2 primitive model vs behavioural
#   model vs exact dot products, 20,000 random tokens + the -128 corner cases.
#   Expect: "prim vs beh mismatches 0 | split vs exact mismatches 0", RESULT: PASS.
set -e
V="$(cd "$(dirname "$0")/.." && pwd)"; X=$V/sim
D=$X/out/dsp_cascade; rm -rf "$D"; mkdir -p "$D"; cd "$D"
source ${XILINX_VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.1/settings64.sh} >/dev/null 2>&1
xvlog --sv $V/rtl/array/dsp_cascade.v $X/tb_dsp_cascade.v $XILINX_VIVADO/data/verilog/src/glbl.v > xvlog.log 2>&1 || { echo XVLOG FAIL; exit 1; }
xelab tb_dsp_cascade glbl -L unisims_ver -s t --timescale 1ns/1ps > xelab.log 2>&1 || { echo XELAB FAIL; exit 1; }
xsim t -R > xsim.out 2>&1
grep -aE "tokens checked|RESULT" xsim.out
