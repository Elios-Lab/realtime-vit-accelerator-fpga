#!/bin/bash
# build_boot.sh APP -- BOOT.BIN and the SD-card files of an M3ViT board run.
#   APP  board     latency, bit-exact check of the encoder output, power rails
#        power_c   the loop with the phase timing used for the energy per inference
#        val500    500 Cityscapes validation images, each checked bit for bit against the integer model (needs VAL)
#   The FSBL, the platform, the bitstream and the program all come from one build. Files of different builds do not boot.
#   env  XSA      default ../vivado/out/bd_f200/system.xsa (written by ../vivado/run_build.sh)
#        BIT      default the bitstream of the same build
#        ACLK_HZ  accelerator clock in Hz. Default: the line "BUILD FREQ_HZ clkw/clk_out1" of that build's log,
#                 else 199980010 (the clock of the board build)
#        IMG      memory image, default ../sim/image/m3_c2.img (SD path m3vit/m3vit.img)
#        VAL      val500 only: the validation file written by build_val_dataset.py (SD path m3vit/val500.bin)
#   Compile settings of the board programs: ACLK_HZ, CC=2u, VAL_RUN=1 for val500, -O2, Vitis 2024.1.
#   Output: out/<APP>/sd/ (BOOT.BIN, m3vit/, md5sums.txt) and the Vitis workspace out/<APP>/ws/.
set -eu
APP=${1:?usage: build_boot.sh board|power_c|val500}
H="$(cd "$(dirname "$0")" && pwd)"
XSA=${XSA:-$H/../vivado/out/bd_f200/system.xsa}
BIT=${BIT:-$(ls -t "$(dirname "$XSA")"/proj/accel_proj.runs/impl_1/*.bit 2>/dev/null | head -1 || true)}
ACLK_HZ=${ACLK_HZ:-$(grep -a "BUILD FREQ_HZ clkw/clk_out1" "$(dirname "$XSA")/build.log" 2>/dev/null | tail -1 | awk '{print $NF}')}
ACLK_HZ=${ACLK_HZ:-199980010}
IMG=${IMG:-$H/../sim/image/m3_c2.img}; IMGN=m3vit.img; SDDIR=m3vit; VAL=${VAL:-}; VALN=""
PF=deitm3_pf; APPN=sys_m3; SRCN=main.c; BOOTN=sys_deit; SYMS="CC=2u"
case $APP in
  board)   SRC=$H/app/main.c ;;
  power_c) SRC=$H/app_power_c/main.c ;;
  val500)  SRC=$H/app/main.c; SYMS="CC=2u VAL_RUN=1"; VALN=val500.bin ;;
  *) echo "APP must be board, power_c or val500"; exit 1 ;;
esac
OUT=$H/out/$APP
source "$H/boot_common.sh"
