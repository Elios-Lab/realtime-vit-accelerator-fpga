#!/bin/bash
# run_census_weight_codes.sh -- INT8 weight quantizer census: how many -128 codes and how many engine weight pairs
#   trigger the 8-bit operand alias (paper: ViT-B 1,829 trigger pairs). Weights only, CPU, about one minute.
#   Inputs (public checkpoints, cached by timm / torch hub / Hugging Face):
#     $1 ViT-B/16 augreg npz, $2 deit_small_patch16_224-cd65a155.pth, $3 Hugging Face cache dir of
#     facebook/deit-tiny-patch16-224. Output: neg128_weight_census.json (+ log on stdout).
G="$(cd "$(dirname "$0")" && pwd)"
C=${CACHE_ROOT:-$HOME/.cache}
VB=${1:-$C/torch/hub/checkpoints/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz}
DS=${2:-$C/torch/hub/checkpoints/deit_small_patch16_224-cd65a155.pth}
DT=${3:-$C/huggingface/hub/models--facebook--deit-tiny-patch16-224}
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} ${PY:-python3} "$G/census_weight_codes.py" "$VB" "$DS" "$DT" neg128_weight_census.json
