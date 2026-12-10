#!/bin/bash
# run_export.sh -- regenerate the golden data of the test image (835 arrays) and the simulation vectors.
#   The deployed calibration is loaded from calib_ViT-B.pt and zfold_ViT-B.json, so the result does not
#   depend on the device (a fresh float calibration rounds differently on another GPU or on the CPU).
#   Expect: "golden_v2 export: 835 arrays", "differing files: 0" against ../sim/vectors/vec_deployed_gfold.
#   Needs: FQ-ViT's code (FQVIT_DIR: models/, config.py, test_quant.py), ImageNet calibration images
#   (IMAGENET_SUBSET/train) and validation images (IMAGENET_DIR/val), PyTorch + torchvision + timm. CPU is enough
#   (about 25 minutes with 2 threads).
set -e
G="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-python3}; OUT=${OUT:-$G/out_export}
mkdir -p "$OUT"; cd "$OUT"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export SMX_PMAX=128 PMACV_W=24 NEG128=census GFOLD_PCT=100 ZP128CAP=1 GFOLD=1
export CALIB_LOAD=$G/calib_ViT-B.pt ZFOLD_FILE=$G/zfold_ViT-B.json
F="--no-lis --strict-parts symqk,h1 --bias-acc --huang-ln --shiftmax --int-res --sv-exact --int-front --int-back"
$PY "$G/int_model.py" $F --export golden_gf --export-img ovf > export.log 2>&1
grep -a "golden_v2 export" export.log
rm -rf vec; $PY "$G/gen_vectors.py" golden_gf/golden_v2.npz vec > gen.log 2>&1
n=$(diff -rq vec "$G/../sim/vectors/vec_deployed_gfold" | wc -l || true)
echo "differing files vs sim/vectors/vec_deployed_gfold: $n"
