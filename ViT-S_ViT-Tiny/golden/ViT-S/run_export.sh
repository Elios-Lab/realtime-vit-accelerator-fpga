#!/bin/bash
# run_export.sh -- the command that produced the ViT-S golden data and simulation vectors of the board flow.
#   Model: timm ViT-S with the fine-tuned checkpoint, calibration and LayerNorm fold scales in checkpoint/.
#   Needs: FQ-ViT's code (FQVIT_DIR), ImageNet (IMAGENET_SUBSET, IMAGENET_DIR), PyTorch + torchvision + timm.
set -e
G="$(cd "$(dirname "$0")" && pwd)"; PY=${PY:-python3}; O=${OUT:-$G/out_export}; mkdir -p "$O"; cd "$G"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} SMX_PMAX=128 PMACV_W=24 NEG128=census GFOLD_PCT=100 ZP128CAP=1
export MODEL=vit_small GFOLD=1 VITS_CKPT=$G/checkpoint/ViT-S_finetuned.safetensors CALIB_LOAD=$G/checkpoint/calib_ViT-S.pt ZFOLD_FILE=$G/checkpoint/zfold_ViT-S.json
F="--no-lis --strict-parts symqk,h1 --bias-acc --huang-ln --shiftmax --int-res --sv-exact --int-front --int-back"
$PY int_model.py $F --export "$O/vits_gf" --export-img ovf > "$O/export.log" 2>&1
echo "EXPORT_DONE rc=$?" >> "$O/export.log"
