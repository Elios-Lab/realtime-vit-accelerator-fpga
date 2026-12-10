#!/bin/bash
# run_board_val.sh -- outputs of the deployed integer model on the 1,000 validation images of the board run (one image
#   per class, IMAGENET_SUBSET/val): input pixels, final encoder output and logits of every image, saved to
#   out_board_val/board_val1k.npz. ../host/build_val_dataset.py turns it into the SD file val1k.bin.
#   Same settings as run_export.sh (deployed calibration loaded from file). Needs the same software and data.
set -e
G="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-python3}; OUT=${OUT:-$G/out_board_val}
mkdir -p "$OUT"; cd "$OUT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export SMX_PMAX=128 PMACV_W=24 NEG128=census GFOLD_PCT=100 ZP128CAP=1 GFOLD=1
export CALIB_LOAD=$G/calib_ViT-B.pt ZFOLD_FILE=$G/zfold_ViT-B.json
F="--no-lis --strict-parts symqk,h1 --bias-acc --huang-ln --shiftmax --int-res --sv-exact --int-front --int-back"
$PY "$G/int_model.py" $F --bs 64 --data "${IMAGENET_SUBSET:-imagenet_fqvit_subset}" --board-out board_val1k.npz > board_val.log 2>&1
grep -a "board goldens\|HITS" board_val.log
