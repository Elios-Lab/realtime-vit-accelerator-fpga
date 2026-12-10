#!/bin/bash
# build_boot.sh MODEL APP -- BOOT.BIN and the SD-card files of a ViT-S (MODEL s) or ViT-Tiny (MODEL t) board run.
#   APP  board     latency, bit-exact check of the encoder output and the logits, 108-iteration loop with the power rails
#        power_c   the same loop with the phase timing used for the energy per inference
#        val1k     1,000 validation images, each checked bit for bit against the integer model (needs VAL)
#   The FSBL, the platform, the bitstream and the program all come from one build. Files of different builds do not boot.
#   env  XSA      default ../vivado/out/bd_<MODEL>_f200/system.xsa (written by ../vivado/run_build.sh MODEL)
#        BIT      default the bitstream of the same build
#        ACLK_HZ  accelerator clock in Hz. Default: the line "BUILD FREQ_HZ clkw/clk_out1" of that build's log,
#                 else 199980010 (the clock of the board builds)
#        IMG      memory image, default ../sim/image/vit<MODEL>_c2.img (SD path vit<MODEL>/vit<MODEL>.img)
#        VAL      val1k only: the validation file written by build_val_dataset.py (SD path vit<MODEL>/val1k.bin)
#   Compile settings of the board programs: ACLK_HZ, DEIT_MODEL=1 (ViT-S) or 2 (ViT-Tiny), VIT_AUG=1, CC=2u,
#   VAL_RUN=1 for val1k, -O2, Vitis 2024.1.
#   Output: out/vit<MODEL>_<APP>/sd/ (BOOT.BIN, vit<MODEL>/, md5sums.txt) and the Vitis workspace out/vit<MODEL>_<APP>/ws/.
set -eu
MODEL=${1:?usage: build_boot.sh s|t board|power_c|val1k}; APP=${2:?usage: build_boot.sh s|t board|power_c|val1k}
case $MODEL in s) DM=1 ;; t) DM=2 ;; *) echo "MODEL must be s or t"; exit 1 ;; esac
H="$(cd "$(dirname "$0")" && pwd)"
XSA=${XSA:-$H/../vivado/out/bd_${MODEL}_f200/system.xsa}
BIT=${BIT:-$(ls -t "$(dirname "$XSA")"/proj/accel_proj.runs/impl_1/*.bit 2>/dev/null | head -1 || true)}
ACLK_HZ=${ACLK_HZ:-$(grep -a "BUILD FREQ_HZ clkw/clk_out1" "$(dirname "$XSA")/build.log" 2>/dev/null | tail -1 | awk '{print $NF}')}
ACLK_HZ=${ACLK_HZ:-199980010}
IMG=${IMG:-$H/../sim/image/vit${MODEL}_c2.img}; IMGN=vit${MODEL}.img; SDDIR=vit${MODEL}; VAL=${VAL:-}; VALN=""
PF=deit${MODEL}_pf; APPN=sys_vit${MODEL}; SRCN=main.c; BOOTN=sys_deit; SYMS="DEIT_MODEL=$DM VIT_AUG=1 CC=2u"
case $APP in
  board)   SRC=$H/app/main.c ;;
  power_c) SRC=$H/app_power_c/main_$([ "$MODEL" = s ] && echo ViT-S || echo ViT-Tiny).c ;;
  val1k)   SRC=$H/app/main.c; SYMS="$SYMS VAL_RUN=1"; VALN=val1k.bin ;;
  *) echo "APP must be board, power_c or val1k"; exit 1 ;;
esac
OUT=$H/out/vit${MODEL}_$APP
source "$H/boot_common.sh"
