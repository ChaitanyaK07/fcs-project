#!/bin/bash
# CPU-scale check of the v3 game loop vs fixed_aug (same budget as the pilot).
cd "$(dirname "$0")/.."
COMMON="--bank data/bank.npz --epochs 12 --steps 80 --batch 12 --crop 2048 --ff 16 --max-filters 128 --norm group --workers 0"
for s in 0 1 2; do
  for arm in fixed_aug game; do
    out=runs/v3_${arm}_s$s
    [ -f $out/train_log.json ] && continue
    python3 scripts/train.py --arm $arm --seed $s --out $out $COMMON > $out.log 2>&1
  done
done
echo V3_DONE
