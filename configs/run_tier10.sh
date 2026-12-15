#!/usr/bin/env bash
# Tier 10, end to end. Run from ~/fcs_robust:
#   nohup bash configs/run_tier10.sh > tier10.log 2>&1 &
# 1. CPU, in the background: dilation control on the Seltmann-label masks (thr 0.1).
# 2. GPU: train the 14 tier-10 runs (resumable), then predict + correlate + report
#    on the real data into results/realdata_t10.
set -u
cd "$(dirname "$0")/.."
# use the project venv if no environment is active (nohup shells don't inherit an activated venv reliably)
if [ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ] && [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
command -v python >/dev/null || { echo "python not found: run 'source .venv/bin/activate' first"; exit 1; }
GPUS="${GPUS:-0}"

mkdir -p results/realdata_t10 results/realdata_dil
[ -e results/realdata_t10/traces ] || ln -s ../realdata/traces results/realdata_t10/traces

( python scripts/realdata.py dilate --src results/realdata/masks --models "fixed_aug_feas_s[0-4]" \
      --widths 5 15 40 --thresh 0.1 --out results/realdata_dil \
  && python scripts/realdata.py correlate --out results/realdata_dil --workers 12 --thresh 0.1 \
  && python scripts/realdata.py report --out results/realdata_dil ) > dil.log 2>&1 &
DIL=$!

GPUS="$GPUS" configs/run_jobs.sh configs/jobs_zenodo_tier10.txt
P=runs_gpu/zenodo_v4/physical
python scripts/realdata.py predict --out results/realdata_t10 \
    --runs "$P/game_resid_s*" "$P/game_tau_s*" "$P/fixed_aug_feas_s[34]" "$P/game_s[34]"
wait $DIL
python scripts/realdata.py correlate --out results/realdata_t10 --workers 16 --thresh 0.5 0.2 0.1
python scripts/realdata.py report --out results/realdata_t10
echo TIER10 DONE
