#!/bin/bash
# Pilot: 3 arms x 3 seeds, CPU scale. Sequential; each run ~5 min on 2 cores.
cd "$(dirname "$0")/.."
COMMON="--bank data/bank.npz --epochs 12 --steps 80 --batch 12 --crop 2048 --ff 16 --max-filters 128 --norm group"
for s in 0 1 2; do
  for arm in baseline fixed_aug game; do
    [ -f runs/${arm}_s$s/train_log.json ] && continue
    extra=""; [ $arm = game ] && extra="--oracle-every 3"
    python3 scripts/train.py --arm $arm --seed $s --out runs/${arm}_s$s $COMMON $extra > runs/${arm}_s$s.log 2>&1
  done
done
echo PILOT_DONE
