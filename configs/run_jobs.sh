#!/bin/bash
# Run a job list across GPUs; each GPU takes every n-th line. Resumable: a run whose
# train_log.json exists is skipped. Each finished run is evaluated immediately.
#
#   GPUS="0" configs/run_jobs.sh configs/jobs_tier1.txt
#   GPUS="0 1 2 3" configs/run_jobs.sh configs/jobs_tier1.txt
#   nohup env GPUS="0 1" configs/run_jobs.sh configs/jobs_tier1.txt > tier1.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
# use the project venv if no environment is active (nohup shells don't inherit an activated venv reliably)
if [ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ] && [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
command -v python >/dev/null || { echo "python not found: run 'source .venv/bin/activate' first"; exit 1; }
JOBS=${1:?job file}
read -r -a G <<< "${GPUS:-0}"
N=${#G[@]}
mkdir -p logs

worker() {
  local gi=$1 gpu=${G[$1]} i=0
  while IFS= read -r cmd; do
    [ -z "$cmd" ] && continue
    if [ $((i % N)) -eq "$gi" ]; then
      out=$(sed -E 's/.*--out ([^ ]+).*/\1/' <<< "$cmd")
      if [ ! -f "$out/train_log.json" ]; then
        mkdir -p "$out"
        echo "[gpu $gpu] start $out $(date +%T)"
        CUDA_VISIBLE_DEVICES=$gpu $cmd > "$out.log" 2>&1 \
          && CUDA_VISIBLE_DEVICES=$gpu python scripts/evaluate.py "$out" --ckpt final >> "$out.log" 2>&1 \
          && CUDA_VISIBLE_DEVICES=$gpu python scripts/evaluate.py "$out" --ckpt best >> "$out.log" 2>&1 \
          && echo "[gpu $gpu] done  $out $(date +%T)" || echo "[gpu $gpu] FAIL  $out (see $out.log)"
      fi
    fi
    i=$((i + 1))
  done < "$JOBS"
}

for gi in $(seq 0 $((N - 1))); do worker "$gi" & done
wait
echo "ALL DONE: $JOBS"
