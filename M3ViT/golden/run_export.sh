#!/bin/bash
# run_export.sh -- the command that produced the M3ViT golden data (129 tokens) and simulation vectors.
#   Calibration: calib_M3ViT.pt (constants of the 500-image validation run). Output: out_export/m3_gf/golden_v2.npz.
#   Needs: FQ-ViT's code (FQVIT_DIR), the M3ViT weights (M3VIT_W), Cityscapes (CITYSCAPES_DIR), PyTorch + torchvision + timm.
set -e
G="$(cd "$(dirname "$0")" && pwd)"; PY=${PY:-python3}; O=${OUT:-$G/out_export}; mkdir -p "$O"; cd "$G"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} SMX_PMAX=128 PMACV_W=24 NEG128=census GFOLD_PCT=100 ZP128CAP=1 MODEL=m3vit
export GFOLD=1 CALIB_LOAD=$G/calib_M3ViT.pt
F="--no-lis --strict-parts symqk,h1 --bias-acc --huang-ln --shiftmax --int-res --sv-exact --int-front"
$PY int_model.py $F --export "$O/m3_gf" --export-img ${IMG:-0} > "$O/export_m3.log" 2>&1
echo "EXPORT_DONE rc=$?" >> "$O/export_m3.log"
