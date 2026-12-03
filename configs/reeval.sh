#!/bin/bash
# Re-score finished runs on the current test sets (final + best checkpoints).
#   GPUS="0" configs/reeval.sh runs_gpu/zenodo_v4/seltmann
# Skips runs whose eval_final.json already has the current testset_version.
set -u
cd "$(dirname "$0")/.."
ROOT=${1:?run root}
VER=$(python3 -c "import sys; sys.path.insert(0, '.'); from fcsr.artifacts import CATALOGUE, HELDOUT, Template, catalogue_hash; print(catalogue_hash(list(CATALOGUE) + list(HELDOUT) + [Template('id')]))")
echo "testset version $VER"
for run in "$ROOT"/*_s*/; do
  run=${run%/}
  [ -f "$run/train_log.json" ] || continue
  if python3 -c "import json,sys; d=json.load(open('$run/eval_final.json')); sys.exit(0 if d.get('testset_version')=='$VER' else 1)" 2>/dev/null; then
    continue
  fi
  echo "re-eval $run"
  CUDA_VISIBLE_DEVICES=${GPUS:-0} python3 scripts/evaluate.py "$run" --ckpt final > /dev/null \
    && CUDA_VISIBLE_DEVICES=${GPUS:-0} python3 scripts/evaluate.py "$run" --ckpt best > /dev/null \
    || echo "FAIL $run"
done
echo "REEVAL DONE"
