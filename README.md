# fcs_robust: game-theoretic robust peak-artifact segmentation for FCS

Builds on Seltmann et al. (2024), the fluotracify 1D U-Net. `PLAN.md` has the design and kill criteria. `RESULTS.md` has the CPU pilot and the v3 check.

## Running on the GPU cluster

All commands run from the repo root, inside `tmux` or `screen` so they survive disconnects.

### 0. Environment (once)

```bash
unzip fcs_robust_gpu.zip && cd fcs_robust
nvidia-smi                                   # note "CUDA Version" (top right)
CUDA_TAG=cu121 bash configs/setup_cluster.sh # cu118 / cu121 / cu124 to match; USE_CONDA=1 for conda
source .venv/bin/activate                    # (or: conda activate fcs_robust)
```

This is a separate environment from the TensorFlow fluotracify one. The last line of setup must print `cuda True`. If it prints `cuda False`, the NVML/driver issue isn't fixed yet; everything still runs with `--device cpu`, just slowly.

### 1. Data: build the bank from the three Zenodo ZIPs (10.5281/zenodo.8074408)

The ZIPs are read in place; nothing is extracted. This replaces the synthetic bank generator: every molecule and artifact trace used for training, validation and testing comes from the dataset.

```bash
Z=/path/to/zenodo                                        # folder holding the three .zip files
python scripts/bank_from_zenodo.py $Z/*.zip --inspect    # seconds; READ THE OUTPUT
python scripts/bank_from_zenodo.py $Z/*.zip              # -> data/bank_zenodo.npz
```

The split of each ZIP comes from its name (`train` / `val` / `test` in the filename). If the names don't say it, state the split explicitly and the original splits are kept exactly:

```bash
python scripts/bank_from_zenodo.py --train $Z/<train>.zip --val $Z/<val>.zip --test $Z/<test>.zip
```

A CSV with no split is refused rather than reshuffled. Folders of extracted CSVs and ZIPs nested inside ZIPs also work, and give an identical bank.

`--inspect` first lists every archive with its split and CSV count, then checks one file:

| Line | Must say | If not |
|---|---|---|
| `split=` per archive | train / val / test, all three present | use `--train/--val/--test` |
| `D=` | a diffusion value | `--d-default X`, or send me the header lines it printed |
| `additivity` | OK | the trace isn't clean + cluster → stop, send me the output |
| `scale recovery (IoU ~ 1)` | OK (≥ 0.9) | the mask is defined differently → send me the output |
| `artifact left outside the mask` | ratio | > 0.1 means the Seltmann labels under-segment for FCS → tier 3 (physical labels) is the main result |

If the mask column isn't detected, pass `--order trace,mask,clean` (the column order inside each triplet). If the column-name row isn't line 13, pass `--header N`.

**The one simulated piece.** The held-out shift test needs cluster physics that the dataset does not contain by design (D_clust = 3 and 0.003). The converter simulates 60 cluster-only traces for each in a few seconds. With `--heldout-n 0` it doesn't, and those 3 held-out test sets are skipped.

### 2. Smoke test (1–2 min)

```bash
python scripts/train.py --arm game --out runs_gpu/_smoke \
  --epochs 2 --steps 10 --ff 64 --max-filters 512 --crop 16384 --batch 8 --amp \
  --workers 4 --oracle-every 1 --lp-every 5
python scripts/evaluate.py runs_gpu/_smoke
```

Check the `sec` field of the epoch lines; the time per run is about `sec`/10 × 250 × 40. If you hit a CUDA out-of-memory error, use `--batch 4`. Then `rm -rf runs_gpu/_smoke`.

### 3. Launch

```bash
python configs/gen_jobs.py          # writes configs/jobs_zenodo_tier{1..4}.txt (bank: data/bank_zenodo.npz)

nohup env GPUS="0" configs/run_jobs.sh configs/jobs_zenodo_tier1.txt > tier1.log 2>&1 &
tail -f tier1.log                   # start/done/FAIL per run
tail -f runs_gpu/zenodo/seltmann/game_s0.log   # per-epoch metrics of one run
```

| Job file | Runs | What it decides |
|---|---|---|
| tier1 | 25 | **main**: baseline, fixed_aug, game, KL-DRO, Hedge × 5 seeds (Seltmann labels) |
| tier3 | 25 | same arms with physical labels (downstream-valid τ_D) |
| tier2 | 18 | ablations: no oracle, no visibility cost, no Cesàro, per-epoch LP, BatchNorm |
| tier4 | 27 | game hyperparameter sweep |

Run order: tier1, then tier3, then tier2 and tier4. With several GPUs use `GPUS="0 1 2 3"`; each GPU takes every n-th job. If another user shares a GPU, list only the free ones.

Each job uses `--workers 6 --threads 4` CPU cores. Reduce these in `configs/gen_jobs.py` if CPUs are short.

A finished run (one with `train_log.json`) is skipped, so a crashed queue can just be relaunched. To redo a run, delete its folder. Each run is evaluated right after training, for both the final and the best checkpoint.

### 4. Results

```bash
python scripts/evaluate.py THRESHOLD --label seltmann   # non-learned baseline
CKPT=final ROOT=runs_gpu/zenodo/seltmann python scripts/compare.py baseline fixed_aug game dro hedge
CKPT=best  ROOT=runs_gpu/zenodo/seltmann python scripts/compare.py baseline fixed_aug game dro hedge
CKPT=final ROOT=runs_gpu/zenodo/physical python scripts/compare.py baseline fixed_aug game dro hedge
CKPT=final ROOT=runs_gpu/zenodo/seltmann python scripts/compare.py game game_nooracle game_novis game_nocesaro game_epochlp
```

Send me the `compare.py` output and `tier*.log`; the kill-criteria decision is made from those.

### SLURM instead of nohup

```bash
#!/bin/bash
#SBATCH --gres=gpu:1 --cpus-per-task=12 --mem=48G --time=48:00:00 -o tier1_%j.log
cd $SLURM_SUBMIT_DIR && source .venv/bin/activate
GPUS="0" configs/run_jobs.sh configs/jobs_zenodo_tier1.txt
```

## Notes on the Zenodo bank

- The converter takes the clean trace as the molecule trace and (trace − clean) as the scaled cluster trace. It recovers each scale from the mask boundary (mask = unscaled cluster > 0.04), so the attacker can recompose artifacts from your data.
- The CSVs don't record which cluster group produced a trace, so `base_c1/c01/c001` draw from one pooled set.
- The held-out cluster physics (D = 3 and 0.003) is simulated, since it is absent from the data by design. `--heldout-n 0` turns this off.
- `scripts/make_bank.py` (the synthetic bank generator) is only used for the CPU pilot (`configs/cpu_v3_check.sh`). It isn't part of the GPU workflow.
- Real AF488 `.ptu` validation isn't wired into this package yet.

## Exceptional-point / mean-field-game study (v4)

The application-agnostic core is in `epgame/`:
- `mfg.py`: finite-state MFG. Pontryagin control Hamiltonian → logit best response; HJB value; Kolmogorov transport; forward–backward sweep; closed loop.
- `spectral.py`: EP tools (bisection, Petermann factor, √ε test, DMD).
- `xlaguerre.py`: X1-Laguerre exact basis and the closed-form secular EP condition.

Tests: `python -m pytest -q tests/test_epgame.py` (6 tests). CPU experiments: `experiments/e1_mfg_ep.py`, `experiments/e2_xlaguerre.py`, `experiments/e2b_secular.py`.

GPU (tier 5, 27 runs, ~2.5 h on one GPU). This uses the visibility-fixed catalogue: calibrated scales and the hard floor `--vis-min 0.7`.

```bash
python configs/gen_jobs.py
nohup env GPUS="0" configs/run_jobs.sh configs/jobs_zenodo_tier5.txt > tier5.log 2>&1 &
# then tier 6 (12 runs, slow attacker switching kappa=0.1)
nohup env GPUS="0" configs/run_jobs.sh configs/jobs_zenodo_tier6.txt > tier6.log 2>&1 &
# afterwards
CKPT=final ROOT=runs_gpu/zenodo_v4/seltmann python scripts/compare.py baseline fixed_aug game mfg_tau0.01 mfg_tau0.03 mfg_tau0.1 mfg_tau0.3 mfg_otto mfg_anneal
CKPT=final ROOT=runs_gpu/zenodo_v4/seltmann python scripts/compare.py fixed_aug mfgk01_tau0.005 mfgk01_tau0.02 mfgk01_tau0.05 mfgk01_tau0.1
python experiments/e3_analyze.py runs_gpu/zenodo_v4/seltmann --out results/e3
tar czf ep_logs.tgz --exclude='*.pt' runs_gpu/zenodo_v4 tier5.log tier6.log results/e3
```

`e3_analyze.py` fits the defender-response model to each MFG run and predicts the closed-loop spectrum and τ_EP from the MFG theory. It compares that with the empirical spectrum of the real loop, using DMD on the logged strategies and losses, against a time-shuffled noise floor.

## Layout

```
fcsr/sim.py        Seltmann-faithful 2D Monte Carlo simulator
fcsr/artifacts.py  Bank (simulated | zenodo formats), composition, catalogue, held-out shifts, label modes
fcsr/data.py       multi-worker artifact stream; follower weights and oracle templates in shared memory
fcsr/model.py      PyTorch port of unet_1d_alt2 (GroupNorm | BatchNorm), BCE + batch-pooled Dice
fcsr/game.py       followers (pessimistic LP + Cesàro | Hedge | KL-DRO), probe set, visibility cost, QPSO oracle
fcsr/qpso.py       user's batched QPSO module, unchanged
fcsr/metrics.py    Dice / prec / sens, multipletau ACF + 2D diffusion fit, cut-and-stitch
scripts/           bank_from_zenodo.py (data), train.py, evaluate.py, compare.py; make_bank.py (CPU pilot only)
configs/           setup_cluster.sh, gen_jobs.py, run_jobs.sh, jobs_*.txt, cpu_v3_check.sh
```

Per-run logs: `history.jsonl` (per epoch) and `solves.jsonl` (every follower solve: D, c, y, value, exploitability, entropy, drift).
