#!/bin/bash
# Kill-criterion follow-up: game lost >0.02 ID Dice -> lower lambda + mixing floor.
cd "$(dirname "$0")/.."
COMMON="--epochs 12 --steps 80 --batch 12 --crop 2048 --ff 16 --max-filters 128 --norm group"
for s in 0 1 2; do
  [ -f runs/gameL03F02_s$s/train_log.json ] && continue
  python3 scripts/train.py --arm game --seed $s --out runs/gameL03F02_s$s $COMMON --oracle-every 3 --lam 0.3 --floor 0.02 > runs/gameL03F02_s$s.log 2>&1
done
echo V2_DONE
