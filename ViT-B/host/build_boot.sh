#!/bin/bash
# build_boot.sh APP -- BOOT.BIN and the SD-card files of a ViT-B board run.
#   APP  board_power  latency, bit-exact check of the encoder output and the logits, 108-iteration loop with the power rails
#        power_c      the same loop with the phase timing used for the energy per inference
#        val1k        1,000 validation images, each checked bit for bit against the integer model (needs VAL)
#   The FSBL, the platform, the bitstream and the program all come from one build. Files of different builds do not boot.
#   env  XSA      default ../vivado/out/bd_f200/system.xsa (written by ../vivado/run_build.sh)
#        BIT      default the bitstream of the same build
#        ACLK_HZ  accelerator clock in Hz. Default: the line "BUILD FREQ_HZ clkw/clk_out1" of that build's log,
#                 else 199980010 (the clock of the board build)
#        IMG      memory image, default ../sim/image/vite_c2_gf.img (SD path vite/vite_c2.img)
#        VAL      val1k only: the validation file written by build_val_dataset.py (SD path vite/val1k.bin)
#   Compile settings of the board programs: ACLK_HZ, CC=2u, VAL_RUN=1 for val1k, -O2, Vitis 2024.1.
#   Output: out/<APP>/sd/ (BOOT.BIN, vite/, md5sums.txt) and the Vitis workspace out/<APP>/ws/.
set -eu
APP=${1:?usage: build_boot.sh board_power|power_c|val1k}
H="$(cd "$(dirname "$0")" && pwd)"
XSA=${XSA:-$H/../vivado/out/bd_f200/system.xsa}
BIT=${BIT:-$(ls -t "$(dirname "$XSA")"/proj/accel_proj.runs/impl_1/*.bit 2>/dev/null | head -1 || true)}
ACLK_HZ=${ACLK_HZ:-$(grep -a "BUILD FREQ_HZ clkw/clk_out1" "$(dirname "$XSA")/build.log" 2>/dev/null | tail -1 | awk '{print $NF}')}
ACLK_HZ=${ACLK_HZ:-199980010}
IMG=${IMG:-$H/../sim/image/vite_c2_gf.img}; IMGN=vite_c2.img; SDDIR=vite; VAL=${VAL:-}; VALN=""
PF=e_c2_pf; APPN=sys_e_c2; SRCN=main.c; BOOTN=sys_e_c2; SYMS="CC=2u"
case $APP in
  board_power) SRC=$H/app_board_power/main.c ;;
  power_c)     SRC=$H/app_power_c/main.c ;;
  val1k)       SRC=$H/app_val1k/main.c; SYMS="CC=2u VAL_RUN=1"; VALN=val1k.bin ;;
  *) echo "APP must be board_power, power_c or val1k"; exit 1 ;;
esac
OUT=$H/out/$APP
source "$H/boot_common.sh"
