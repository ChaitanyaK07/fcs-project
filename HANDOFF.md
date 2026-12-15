# FCS project: session handoff (2026-12-01)

Read this first in a new chat. It records where the work stands, what was decided, what the numbers are, and what's pending. Detailed results are in the project docs `robust-unet/PLAN.md`, `robust-unet/RESULTS.md` and `robust-unet/RESULTS_EP.md`.

---

## 1. Goal (as stated by Sri)

- **Paper.** The game loop is the centre of the paper, not FCS: Pontryagin control Hamiltonians integrated with HJB into a mean-field game (MFG) algorithm. It studies how **exceptional points (EPs)** show up in, and can be exploited through, game elements: best responses, payoffs and schedules. It also uses **exceptional (X1) Laguerre polynomials**. FCS peak-artifact segmentation (the Seltmann et al. 2024 fluotracify U-Net) is shown as the **application**.
- **Working rule.** Sri said: do **not** draft the paper yet. Run experiments first, then write.
- **Style.** Sri prefers direct, honest assessments and short answers, with file path and line references for code.

---

## 2. Infrastructure and how to run things

- **GPU cluster:** `bits-GENOAD8X-2T-BCM`, user `chaitanya`, no sudo. The NVML issue is fixed and the GPU works. Tier 1 took about 5 min per run.
- **On the cluster:**
  - Code lives in `~/fcs_robust`, unpacked from the v4 zip. Its venv is `~/fcs_robust/.venv`.
  - The bank is `~/fcs_robust/data/bank_zenodo.npz`, built from the 3 Zenodo ZIPs of record 8074408.
- **Pain point:** Sri finds redeploying full zips hard. **Never ask for a full-zip redeploy again.** Use one of these:
  1. **GitHub (in progress).**
     - Repo `ChaitanyaK07/fcs-project`, private. Sri must create it **empty** on github.com/new; this session can't create repos.
     - Then the assistant attaches it with `add_repo(owner="ChaitanyaK07", repo="fcs-project", access="push")` and pushes the local repo (already committed: 47 files, branch `main`, commit `f2954fa`).
     - Sri then clones to `~/fcs-project` and symlinks `.venv`, `data/bank_zenodo.npz` and `runs_gpu` from `~/fcs_robust`.
     - Later updates are just `git pull`.
     - **Status: live.** `https://github.com/ChaitanyaK07/fcs-project` (private, branch `main`) holds the full code, configs, CPU results and this handoff. Clone it on the cluster and use `git pull` for updates. A new chat can attach it with `add_repo` (push access) and push to it.
  2. **Overlay updates.**
     - Small zips containing only the changed files, applied with `unzip -o ~/update_XX.zip -d ~/fcs_robust && cat ~/fcs_robust/UPDATE_NOTES.txt`.
     - `update_01.zip` was sent: tier 6 in `gen_jobs.py`, a time-grid fix in `epgame/mfg.py`, a faster secular solver in `epgame/xlaguerre.py`, and the README.
     - Unknown whether Sri applied it.
- **Job runner:** `GPUS="0" configs/run_jobs.sh configs/jobs_zenodo_tierN.txt`. It is resumable (it skips runs that already have `train_log.json`) and evaluates the final and best checkpoints automatically.
- **Linked Windows laptop:** `chaitanya-sarvan` is linked through the desktop app. It is **not** the cluster and has no connected folders. Results come from Sri uploading tarballs.

---

## 3. Code layout (repo `fcs_robust` / `fcs-project`)

```
fcsr/sim.py          Seltmann-faithful 2D Monte Carlo simulator (molecule + cluster traces separate)
fcsr/artifacts.py    Bank (simulated | zenodo formats), artifact composition, catalogue (13 templates),
                     held-out shifts, label modes seltmann|physical, visibility fraction,
                     v4: bank-calibrated "relative" scales (scale_ref = median mol std / 2.76)
fcsr/data.py         multi-worker artifact stream; follower weights in shared memory
fcsr/model.py        PyTorch port of unet_1d_alt2 (GroupNorm|BatchNorm); BCE + batch-POOLED Dice
fcsr/game.py         followers: pessimistic LP (+Cesàro) | hedge | kl_dro | mfg (Pontryagin/HJB/Kolmogorov);
                     tau schedules const|otto|anneal; ProbeSet; plausibility (struct cost + w_vis*(1-vis));
                     hard visibility floor (--vis-min 0.7); QPSO oracle (user's qpso.py); empirical_spectrum (DMD)
fcsr/qpso.py         user's Laughlin-QPSO, unchanged
fcsr/metrics.py      Dice/prec/sens, multipletau ACF + 2D diffusion fit, cut-and-stitch tau_D error
scripts/             bank_from_zenodo.py (reads the 3 ZIPs in place; --inspect), make_bank.py (CPU pilot only),
                     train.py, evaluate.py, compare.py (ROOT=..., CKPT=final|best, detectable subsets)
configs/             gen_jobs.py (tiers 1-6), run_jobs.sh, setup_cluster.sh, jobs_zenodo_tier*.txt
epgame/              APPLICATION-AGNOSTIC core for the paper:
  mfg.py             finite-state MFG: Pontryagin KL-control Hamiltonian -> logit best response (temp tau),
                     stationary/finite-horizon HJB, Kolmogorov, defender response, closed loop, fb_sweep,
                     maximality check, Monte-Carlo agent value check
  spectral.py        Jacobian, eigen + Petermann factor, EP bisection, sqrt-eps response, DMD
  xlaguerre.py       X1-Laguerre basis, Doob-transformed exact diffusion, Galerkin/FD, closed-form secular EP
experiments/         e1_mfg_ep.py, e2_xlaguerre.py, e2b_secular.py, e3_analyze.py (GPU-run analysis)
tests/test_epgame.py 6 tests, all pass
results/             e1/, e2/ JSON (CPU results), RESULTS_EP.md
```

---

## 4. Chronology and key findings

### 4.1 Pilot (CPU, re-simulated data): `RESULTS.md`
- Zenodo was blocked in the cloud sandbox, so the simulator was re-implemented from Seltmann's Methods. Its τ_D values match the paper's table exactly. The baseline reaches prec 0.98 / sens 0.84–0.88.
- **Bug found:** per-sample soft Dice is degenerate on crops with an empty mask. Switched to batch-pooled Dice.
- **Correction to `note.txt`:** its LP `min_y y·D` is the *optimistic* follower. The pessimistic version is `max_y y·D` subject to the ε-best-response constraint.
- **Catalogue augmentation** beat the baseline: +0.12 catalogue Dice, +0.07 held-out.
- **The v3 game** (Cesàro, LP every 20 steps, λ warmup, visibility cost) was stable but only on par with uniform augmentation.

### 4.2 Tier 1 on GPU with the Zenodo data (5 seeds, Seltmann labels)

Dice:

| arm | ID | catalogue mean | held-out mean |
|---|---|---|---|
| baseline | **0.902** | 0.534 | 0.675 |
| fixed_aug | 0.891 | **0.575** | **0.679** |
| game (LP) | 0.876 | 0.561 | 0.667 |
| dro | 0.881 | 0.564 | 0.658 |
| hedge | 0.879 | 0.541 | 0.647 |

- **Game vs fixed_aug:** −0.015 ID, −0.014 catalogue, −0.012 held-out; all 95% CIs exclude 0. Under the kill criterion, the LP game as run fails.
- **Cause:** the attacker put 84–94% of its mass on templates that are mostly invisible in Zenodo intensity units. The visibility cost (0.6–1.0) was smaller than the loss on invisible labels (~1.4). The dim templates were absolute-scaled to the simulator's units.
- **Real gain from augmentation:** precision on bleached traces went from 0.40 to 0.89.
- **The Seltmann labels are downstream-valid on Zenodo:** cut-and-stitch takes the τ_D error from 0.68 to ~0.07 for every arm, so tier 3 (physical labels) isn't needed. On the ID test, Dice differences don't move τ_D.
- **v4 fix:** relative template scales calibrated to each bank, plus a hard visibility floor applied in the follower, the oracle, model selection and `compare.py`.

### 4.3 MFG and exceptional points (CPU): `RESULTS_EP.md`
- **E1a, consistency:** an MC agent following the Pontryagin control matches the HJB value; the gap is O(dt): 0.0053 → 0.0032 → 0.0015. Maximality holds.
- **E1b, EPs exist** generically in the best-response temperature τ.
  - G2 numerical τ_EP = 1.333333, equal to the closed form.
  - Random games have 2–4 EPs each.
- **E1c, √ε law at the EP:** slope 0.50–0.68 at the EP vs 1.00 away, in all 13 cases. Petermann factor 10⁸–10¹¹.
- **Phase scan (324 games):** a *dominant* EP (coalescing pair = slowest mode) needs slow attacker switching relative to defender patching.
  - Dominant in all games at κ ≤ 0.056.
  - None at κ = 1; at κ = 0.56 only one combination has any (1 of 4 games).
  - For G2: 2κ < η/2 + φ.
- **E1d, exploitation:**
  - The attacker's best payoff perturbation gives spectral leverage that peaks exactly at τ_EP (10²–10³× larger).
  - It hurts the defender's *convergence rate* only when the EP is dominant: G2 slow, 2 vs ~10⁻⁵. So exploitation is real but conditional.
- **E1e, Otto schedule (heat-engine analogy, Zhang et al. arXiv:2210.12975): negative.** The lowest fixed τ won in all 11 cases; Otto added oscillation.
- **E2, X1-Laguerre:**
  - Verified symbolically: T_k[L̂_n] = −(n−1)L̂_n.
  - The Doob transform h = L̂_1 gives an exact reversible diffusion G = x∂² + b̃∂ with eigenfunctions L̂_n/L̂_1 and stationary density π ∝ xᵏe⁻ˣ(x+k+1)²/(x+k)².
  - The Galerkin spectrum is exact (6e-14 vs Laguerre 2e-3). But EP location converges no faster than classical Laguerre, because the payoff expansion dominates the error.
- **E2b, the real contribution:** a closed-form secular EP condition, λ + φ + S₁/S₂ = 0 with τ = η·S₂. It matches bisection to 1e-12–1e-14, runs 20–40× faster, and gives a 21×21 EP map in 3.7 s.
- **FCS-calibrated MFG** (fitted from tier-1 logs: η = 0.53, φ = 0.042 per solve, R² = 0.045, weak):
  - EPs at τ ≈ 0.007–0.09 for κ = 0.1; none dominant at κ ∈ {0.1, 0.05, 0.02}.
  - **Pre-registered prediction:** the real loop's slowest mode stays real; there is no special τ_EP effect on robustness.

### 4.4 Reference material reviewed
- **Pontryagin docx zip:** background only.
- **`differential_game_-_adversarial.zip`** (protein/PIA code):
  - Reused: `qpso.py`.
  - Patterns only: CesaroTracker, shield-style selection.
  - Not used: protein-specific priors.
  - **Bug:** the `samplers.py` X1 sampler uses L^(α+1), which is non-orthogonal (Gram error 11.3). Sri's own `Exceptional_Laguerre_1D` solver uses the correct L^(α) (2.5e-12). Fix it by copying `_lhat`.
- **`Exceptional_Laguerre_1D`** (Stieltjes FMM solver): 25/25 tests pass. Optional use as quadrature/collocation nodes.
- **`Hamiltonian_FMM`** (BKT 16-dim fermionic toy model): 58/58 tests pass. Not applicable to FCS.
- **`Exceptional_points_resources`:**
  - Key paper: Zhang et al. 2022, Liouvillian EP in an ion heat engine; EP at γ_eff = 4Ω.
  - The FCS doc's EP-proximity payoff and "stay below the EP" equilibrium are implemented as measurable quantities.
  - Exceptional polynomials ≠ exceptional points.
- **MERLIN integration doc:** protein FMM/X1/SUSY architecture. Only the game parts are generic.

---

## 5. GPU status (updated 2026-12-03)

- **Tiers 5–8 are done, 62 runs on the v4 catalogue.** Logs are on the `results-ep` branch (tier5/6, tier7, reeval, tier8 tarballs). Analysis: `RESULTS_EP.md` and `results/e3/`.
- **Test-set cache bug (fixed).** Tiers 5–7 had originally been scored on stale dim test sets. All runs were re-scored (`testset_version ac2d772212`).
- **Current verdict (5 seeds), LP game vs fair uniform baseline (`fixed_aug_feas`):**
  - worst held-out +0.058 (p = 0.007);
  - worst catalogue +0.072 (p = 0.007), with complete seed separation;
  - ID and held-out mean tied;
  - the gain is on the bleaching axis; it costs shot/dropout.
- **EPs** don't govern the FCS loop: the slowest mode is real in 24/24 predicted and 0/24 empirical runs.
- **Workflow:** Sri runs `git pull` in `~/fcs_robust` (a checkout of `main`) and pushes result tarballs to the `results-ep` branch. Sri asked to be told what changed and given the pull commands after every push.
- **Real data (AF488 ± DiO-LUV, 864 .ptu files).** Pipeline: `scripts/realdata.py`, with stages traces / predict / correlate / report.
  - Zero false positives on the clean control.
  - Correction removes about 60% of the log-bias of the dye transit time.
  - At matched data removal, the game is no better than fixed_aug_feas.
  - The residual is under-segmented dim vesicle signal.
  - See `RESULTS_EP.md` § Real data.
- **Tier 9 (physical labels, done 2026-12-04).** Best real-data result: physical fixed_aug_feas @0.1 gives 2sp error 0.196 vs 0.301 for the best Seltmann setting (p = 0.018), a_fast 0.88 vs clean 0.91, and no clean false positives. But it removes 31% of bins, and at equal removal per file it is not better placed than Seltmann masks: the gain is coverage. Under physical labels the game loses its simulated worst-case edge and is no better on real data. See `RESULTS_EP.md` § Tier 9.
- **Tier 10 (downstream-payoff game, done 2026-12-15): negative.** The attacker scored by residual artifact variance (`resid`) or τ error (`tau`) fails the pre-registered test: game_resid vs fixed_aug_feas on real data 0.179 vs 0.205 (p = 0.24), no difference at matched removal; game_tau and the Dice game are worse (p = 0.024). Both are worse in simulation; resid abandons bleach. Dilation control: widened Seltmann masks are clearly worse than physical labels at equal removal. Final FCS recommendation: physical labels + fixed_aug_feas @ threshold 0.1. See `RESULTS_EP.md` § Tier 10.
- **Addendum:** Sri wants an addendum to an existing report (not in the project); waiting for Sri to attach it.
- **Gotcha:** physical and Seltmann runs share run names, so real-data masks for the physical runs live in `results/realdata_phys/` (traces symlinked). `predict` now refuses to reuse a mask written by another run (`48a2ec9`).

## 6. Kill criteria (`PLAN.md`, still in force)

- **Game vs fixed_aug:** if the game is no better on worst-case catalogue Dice **and** held-out Dice, drop the game claim.
- **Clean-accuracy cost:** if the game loses more than 0.02 ID Dice vs baseline, report it and tune.
- **EP claims:** claim only what's measured. If the real loop's regime change doesn't match the spectral prediction, drop the "EP governs the real loop" claim and keep the EP theory as theory with synthetic and calibrated games.
- **Quantum bottleneck:** deferred. If it's ever done, it needs a matched-parameter MLP control.

---

## 7. Open questions and next steps

1. Push the repo once Sri has created the empty `fcs-project` repo.
2. Tiers 5–6 are analysed (see §5).
3. Possible next experiments (Sri decides):
   - a better defender-response model (R² is only 0.045);
   - the EP-proximity attacker payoff in the real loop;
   - a DMD noise-floor study with longer runs;
   - real AF488 `.ptu` validation (not wired up yet).
4. Fix the X1 sampler bug in the protein code (`samplers.py`) if that project continues.
5. **Paper:** only after experiments, and only when Sri asks. Framing: the MFG/EP theory is the core; FCS is one application; the negative results (Otto, the X1 accuracy claim, non-dominant EPs in FCS) are reported honestly.

---

## 8. `.gitignore` used

```
data/
*.pt
*.npz
*.pkl
runs/
runs_gpu/
runs_v1_perSampleDice/
logs/
.venv/
__pycache__/
*.pyc
.pytest_cache/
*.log
```
