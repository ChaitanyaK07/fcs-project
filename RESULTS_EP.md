# Exceptional points in the attacker–defender MFG: experiment log

This is an experiment record, not a paper draft. Code is in `epgame/` (application-agnostic) and `experiments/`. Tests: `tests/test_epgame.py` (6/6 pass).

## Model

- **Attacker:** a population over M strategies (artifact templates in the FCS application).
  - Pontryagin control Hamiltonian with KL-costed switching rates. Maximising it gives the logit best response α*_jk = κ·exp((u_k − u_j)/τ), with temperature τ.
  - Values come from the HJB equation (stationary or finite-horizon).
  - The population is transported by the Kolmogorov equation.
- **Defender:** the mean-field response is v̇_j = −η·m_j·(v_j − vmin_j) + φ·(v0_j − v_j).
- **Payoff:** r_j = v_j − c_j.

## E1a: the Pontryagin, HJB and Kolmogorov parts are consistent

| dt | HJB residual | MC agent value − HJB u_j(0) (3 strategies; SE ≈ 0.0005) | maximality |
|---|---|---|---|
| 0.01 | 2.1e-3 | +0.0053, +0.0048, +0.0035 | ≤ 0 (worst −1.2e-5) |
| 0.005 | 1.1e-3 | +0.0032, +0.0022, +0.0015 | ≤ 0 |
| 0.0025 | 5.3e-4 | +0.0015, +0.0013, +0.0014 | ≤ 0 |

A single agent following the Pontryagin control earns the HJB value. The gap shrinks as O(dt), consistent with the first-order scheme.

## E1b–E1e: exceptional points in the best-response temperature τ

**Games:**
- G2: 2 strategies, analytic EP.
- R0–R4: random games, 5 strategies each.
- FCS: 12 templates, calibrated from the tier-1 logs. The defender fit is weak (R² = 0.045).

**Regimes:** "fast" means κ = 1 and "slow" means κ = 0.2; in both, η = 2 and φ = 0.2.

1. **EPs exist generically.**
   - Every random game has 2–4 EPs in τ.
   - G2: the numerical τ_EP = 1.333333 equals the closed form.
   - FCS-calibrated game: no EP at κ = 1; at κ = 0.2, 5 EPs at τ = 0.014–0.030.
2. **√ε signature (E1c).** Under a random perturbation of size ε, the eigenvalue shift has log–log slope 0.50–0.68 at the EP and 1.00 at 0.3× and 3× τ_EP. This holds in all 13 cases. The Petermann factor at the EP is ~10⁸–10¹¹.
3. **When an EP is dominant (phase scan, 324 games over κ × φ).**
   - "Dominant" means the coalescing pair is the slowest mode, so it sets convergence.
   - Dominant EPs occur for slow attacker switching: all games at κ ≤ 0.056, and fewer as κ grows.
   - None at κ = 1. At κ = 0.56 only one combination has any (1 of 4 games).
   - For G2 the analytic condition is 2κ < η/2 + φ.
4. **Attacker exploitation of the EP (E1d).** Here the attacker best-responds by shifting one template's payoff by ε. Two outcomes are measured:
   - **Spectral leverage** (largest eigenvalue displacement per unit ε) peaks exactly at τ_EP in every game. It is 10²–10³ larger there than at 0.1× or 10× τ_EP.
   - **Convergence-rate leverage** (the effect on the defender's convergence rate) peaks at τ_EP only when the EP is dominant: in slow G2 it is 2 at the EP vs ~10⁻⁵ away. When the EP is not dominant, the leverage just grows as τ falls.
   - **Conclusion:** EP exploitation is real but conditional. It hurts the defender only when the EP sits in the slowest mode.
5. **Otto-cycle schedule (E1e): negative.**
   - In all 11 game/regime cases, the lowest fixed temperature (0.1×τ_EP) gives the lowest time-averaged worst-case vulnerability.
   - Otto schedules (0.3↔3 and 0.1↔10 × τ_EP) never beat it, and they add oscillation in the tail (std 0.02–0.05).
   - Annealing is in between.
   - The heat-engine mechanism (strokes on either side of the EP) gives no benefit as a training schedule in this model.
6. **Nonlinear check.** DMD on simulated nonlinear trajectories recovers the Jacobian's two slowest eigenvalues. The median relative error is 0.25–9% across games; the worst single point is 88%, on fast modes with low energy.

## E2: exceptional (X1) Laguerre basis for a continuous-state MFG

**Construction, verified symbolically:**
- T_k[L̂_n] = −(n−1)·L̂_n.
- The Doob transform with h = L̂_1 gives a Markov generator G = x∂² + b̃(x)∂. Its eigenfunctions are the rational functions L̂_n/L̂_1, with eigenvalues −(n−1).
- G is reversible with stationary density π ∝ xᵏe⁻ˣ(x+k+1)²/(x+k)².
- So this is an exactly solvable population diffusion with a rational drift.

**Results:**
1. **Exactness.** The Galerkin eigenvalue error is 6e-14 for the X1 basis at N = 8, vs 2e-3 for classical Laguerre. The X1 error grows to 9e-7 at N = 24 because of monomial ill-conditioning.
2. **EP location vs N.** The X1 and Laguerre Galerkin bases converge at similar rates: 1e-8 to 1e-13 at N = 24, depending on the payoff profile. Finite volumes reach 1e-4 to 1e-6 at N = 400. Exactness of the generator does *not* buy faster EP convergence, because the payoff profile's expansion dominates the error.
3. **Closed-form EP condition (E2b), the actual contribution of the exceptional basis.**
   - Because G is diagonal, the linearised MFG becomes diagonal plus rank one.
   - Its eigenvalues solve the secular equation λ + φ + (η/τ)·Σ s_n/(λ + μ_n) = 0, with s_n ≥ 0.
   - An EP is a double root: λ + φ + S₁/S₂ = 0 and τ = η·S₂.
   - This matches brute-force bisection to 1e-12 to 1e-14 at every N, for both payoff profiles, and is 20–40× faster.
   - It gives the full 21×21 (η, φ) EP map in 3.7 s.

## E3: real FCS loop (GPU, tiers 5–6, 39 runs, 3 seeds, Zenodo data). Done 2026-12-03

**Setup.** This is the v4 catalogue: bank-calibrated scales plus the hard visibility floor (0.7). Outputs are in `results/e3/`: `compare_tier56_{final,best}.txt` and `e3.json`.

**Scale calibration didn't work, but the floor did.** On Zenodo, the dim templates are still mostly invisible on the test sets (dim 0.26, vdim 0.05, dim_shot 0.31, dim_bleach 0.12). What fixed the game is the hard floor, which removes them from the attacker's action set, plus reporting on the detectable subset.

**Dice (final checkpoint, mean over 3 seeds):**

| arm | ID | detectable-catalogue mean | detectable-catalogue worst | held-out mean |
|---|---|---|---|---|
| baseline | 0.899 | 0.796 | 0.595 | 0.677 |
| fixed_aug | 0.901 | 0.855 | 0.708 | **0.693** |
| game (LP) | 0.902 | 0.851 | **0.784** | 0.680 |
| mfg τ=0.01 | 0.900 | 0.858 | 0.773 | 0.682 |
| mfg τ=0.03 | 0.901 | 0.859 | 0.769 | 0.675 |
| mfg τ=0.1 | 0.902 | 0.863 | 0.743 | 0.689 |
| mfg τ=0.3 | 0.900 | 0.855 | 0.712 | 0.689 |
| mfg Otto (0.01↔0.3) | 0.902 | 0.860 | 0.768 | 0.687 |
| mfg anneal | 0.900 | 0.856 | 0.778 | 0.680 |
| mfg κ=0.1, τ ∈ {0.005, 0.02, 0.05, 0.1} | 0.899–0.903 | 0.848–0.864 | 0.748–0.779 | 0.679–0.686 |

- **The v4 fix removed the ID penalty.** Every arm scores 0.899–0.903 on ID (tier 1: game −0.026).
- **The game helps on the worst detectable template.** Game 0.784 vs fixed_aug 0.708 vs baseline 0.595. The worst template is bleach; per template, the game gets 0.78 vs 0.71 for fixed_aug.
- **On held-out shifts, fixed_aug is still best.** Paired per-trace bootstrap:
  - game − fixed_aug: held-out −0.013 [−0.022, −0.005]; detectable-catalogue mean −0.004 [−0.017, +0.008]; ID +0.001 (n.s.).
  - mfg τ=0.01 − fixed_aug: held-out −0.011 [−0.020, −0.002]; catalogue +0.008 [+0.002, +0.015].
  - mfg τ=0.01 − game: detectable-catalogue +0.007 [+0.001, +0.013].
- **Kill-criteria reading.** The game beats fixed_aug on worst-case catalogue Dice but not on held-out shifts (row 2), so the claim is limited to the restricted game. There is no clean-accuracy cost.
- **Temperature has a monotone effect.** Worst detectable Dice falls steadily as τ rises (0.773 → 0.769 → 0.743 → 0.712), with no special behaviour near any τ_EP.
- **Schedules.** Otto − τ=0.01 and anneal − τ=0.01 are within noise on every metric. This matches the CPU result (E1e): Otto doesn't help.
- **Downstream.** τ_D error after cut-and-stitch is 0.068–0.077 for every arm; Dice differences don't move τ_D.

**Tier 8 confirmation: 5 seeds, pre-registered endpoints (2026-12-03).** Outputs: `results/e3/compare_5seed_{final,best}.txt`. Endpoints are the per-seed worst set, compared with a permutation test over seeds against `fixed_aug_feas`.

| arm (final ckpt, n=5) | worst held-out | worst catalogue | held-out mean Δ | ID |
|---|---|---|---|---|
| fixed_aug_feas | 0.644 ± 0.026 | 0.718 ± 0.019 | (ref) | 0.900 |
| **game (LP)** | **0.702 ± 0.007** (+0.058, p = 0.007) | **0.790 ± 0.014** (+0.072, p = 0.007) | −0.001 [−0.011, +0.007] | 0.902 |
| game_mix0.5 | 0.693 ± 0.032 (+0.049, p = 0.055) | 0.778 ± 0.013 (+0.059, p = 0.009) | +0.001 | 0.900 |
| mfg τ=0.1 | 0.665 ± 0.038 (+0.020, p = 0.37) | 0.747 ± 0.022 (+0.028, p = 0.09) | +0.000 | 0.901 |

- **Game: complete separation.** Every game seed beats every baseline seed on both endpoints:
  - worst held-out: game 0.690–0.710 vs baseline 0.609–0.673;
  - worst catalogue: game 0.774–0.809 vs baseline 0.694–0.740.
- **Robust to checkpoint choice.** The best checkpoint gives the same picture: +0.065 / +0.087, p ≈ 0.01.
- **Same worst set everywhere.** The worst held-out set is ho_bleach_strong_dim for every arm and seed.
- **Trace-level check.** On that set: +0.058 [+0.040, +0.077].
- **Effect size.** It shrank from +0.082 at 3 seeds to +0.058 at 5, but stays significant.
- **No cost on clean data.** ID and held-out mean are tied.
- **Verdict.** The pre-registered worst-case claim holds for the LP game on simulated data. Caveat: the gain sits on the bleaching axis and costs shot/dropout robustness (see the per-set table below).

**Corrected re-evaluation (2026-12-03, all 54 runs, testset_version ac2d772212).** This supersedes the dim-set and held-out averages below. All 16 test sets are now visible (vis 0.82–1.0). Outputs: `results/e3/compare_reeval_{final,best}.txt`.

Final checkpoint, 3 seeds, vs `fixed_aug_feas`:

| arm | ID | catdet mean | catdet worst | held-out mean | held-out worst |
|---|---|---|---|---|---|
| fixed_aug_feas | 0.899 | 0.866 | 0.705 | 0.846 | 0.625 |
| baseline | 0.899 | 0.819 | 0.595 | 0.815 | 0.611 |
| game (LP) | 0.902 | 0.860 | **0.784** | 0.846 | **0.707** |
| game_mix0.5 | 0.899 | 0.869 | 0.770 | 0.844 | 0.670 |
| mfg τ=0.1 | 0.902 | **0.872** | 0.743 | 0.844 | 0.646 |
| mfg τ=0.03 mix0.25 | 0.902 | 0.870 | 0.758 | 0.845 | 0.661 |

Paired per-trace bootstrap (game − fixed_aug_feas):
- **Held-out mean:** −0.001 [−0.010, +0.009], i.e. tied.
- **Per set:**
  - ho_bleach_strong_dim **+0.082** [+0.061, +0.107]
  - bleach **+0.078** [+0.040, +0.118]
  - ho_shot_extreme −0.028
  - ho_dropout_many_shot −0.040
  - shot −0.047
  - dim −0.016; bright −0.018

**Reading.** The game reallocates robustness toward the hardest axis, bleaching. It generalises along that axis to an unseen, stronger shift (bleach k 3–4 vs the catalogue's 0.5–2, plus dim clusters), raising the worst held-out set by +0.08. Mean held-out and ID are unchanged. The cost is the shot and dropout axes.

Kill-criteria reading: the game now beats the fair baseline on both worst-case endpoints (catalogue and held-out) with no ID or mean cost, so row 2 no longer applies. Caveats:
- the held-out worst set lies on the same axis as the catalogue's worst template;
- 3 seeds only.

Tier 8 adds seeds 3–4 for confirmation. Its primary endpoints, ho_worst and catdet_worst vs fixed_aug_feas, are fixed before those runs.

mfg τ=0.1 is the most balanced arm: catdet mean +0.007 [+0.002, +0.013], held-out mean −0.002 (n.s.), bleach +0.037, ho_bleach_strong_dim +0.021.

**Bug found 2026-12-03 (affects dim sets only).** `evaluate.py` cached test sets per bank and label, not per template definition. Tiers 5–7 trained on v4's bank-calibrated dim templates, but were scored on tier-1 (absolute-scale) test sets for 6 sets: dim, vdim, dim_shot, dim_bleach, ho_c3_dim and ho_bleach_strong_dim. Their "invisibility" (vis 0.05–0.31) is an artefact of that.
- All other sets are unaffected, including every visible held-out set used below.
- Fix: the cache is now keyed by a hash of all template definitions, and each `eval_*.json` records `testset_version`.
- `configs/reeval.sh` re-scores finished runs. Averages that include the dim sets are pending re-evaluation.

**Tier 7 (coverage vs worst case, 15 runs; numbers here are from the pre-correction scoring, held-out on 4 sets).** None of these arms beats a fair uniform baseline on the visible held-out sets. The fair baseline is `fixed_aug_feas`, uniform over visible templates, with held-out-detectable 0.883. Final checkpoint vs fixed_aug_feas:
- `game_mix0.5`: −0.014 [−0.025, −0.005]
- `mfg_tau0.03_mix0.25`: −0.009 [−0.020, −0.001]
- `mfg_tau0.03_mix0.5`: −0.014
- `mfg_tau0.01_mix0.5`: −0.027
- LP game: −0.023

The mixes keep part of the worst-template gain (0.74–0.77 vs 0.705).

Training-mass audit:
- The LP attacker gave shot 0.0% and dropout 0.6% of training mass; it spent it on bleach (16%), on oracle templates (13%) and on extra base_c01 (+14%).
- The oracle's added templates sit at the dim corner (log10 scale 1.95) with bleach 2.0.

**Visible-only held-out sets.** Two held-out sets are mostly invisible (ho_c3_dim 0.28, ho_bleach_strong_dim 0.11). On the 4 visible ones, fixed_aug leads every game:
- game − fixed_aug: −0.020 [−0.033, −0.010]
- MFG τ=0.01: −0.019; Otto: −0.018; κ=0.1, τ=0.1: −0.013 [−0.026, −0.001]

The losses are concentrated in shot_extreme (−0.025) and dropout_many_shot (−0.034). The game concentrates on the worst template (bleach) and under-trains shot noise and dropout. This is the classic minimax coverage loss. Temperature traces the trade-off, and fixed_aug sits at its τ→∞ end. Tier 7 tests coverage mixing and a fair uniform baseline (visible templates only).

**EP analysis (`experiments/e3_analyze.py`).**
- **Defender-response fit:** R² median 0.24 (range 0.13–0.43). That's better than tier 1 (0.045) but still modest.
- **Predicted (MFG calibrated per run):**
  - EPs exist in τ for most runs: 1–5 per run, at κ=0.5 mostly in 0.003–0.05, at κ=0.1 in 0.003–0.28.
  - At their own τ, 14 of 24 constant-τ runs have complex (oscillating) modes.
  - But the predicted slowest mode is real in **24/24** runs, with decay ≈ 0.087 per solve, close to the fitted defender forgetting φ ≈ 0.077. No EP is dominant.
- **Empirical (DMD on the real loop's y, D trajectories):**
  - The slowest mode is complex in **0/24** runs.
  - The time-shuffled surrogate gives a complex slowest mode 78% of the time (median), so the real loop is measurably non-oscillatory, not just undetectable.
- **Pre-registered prediction confirmed.** In the FCS application the slowest mode stays real and no EP governs convergence or robustness. This matches the phase scan: EP dominance needs attacker switching slower than defender patching, and here the defender's own relaxation is slowest.
- **What this means for EP claims in the FCS application.** EPs are present in the fast modes, but they aren't exploitable via the convergence rate. The EP-governed regime (E1d, slow G2) is demonstrated only in synthetic and analytic games.

**Implementation fix during the analysis.** At small τ the logit rates make the closed loop stiff, and RK45 relaxation took more than 10 minutes per point. `epgame/mfg.py:equilibrium` now relaxes with LSODA (78 s worst case).


## Real data: AF488 ± DiO-LUV `.ptu` (Seltmann's Zenodo data, 2026-12-03)

**Data.** 424 clean AF488 recordings and 440 AF488 + DiO-LUV recordings (peak artifacts). Each is 10 s, T3 mode, single channel, at ~350 kHz (clean) and ~490 kHz (with LUVs).

**Pipeline.** `scripts/realdata.py` (Seltmann's method): 1 ms traces → U-Net mask at threshold 0.5 → cut and stitch on 1 µs bins → multipletau ACF → fit.

**v1 results** (`results/realdata/report_v1.csv`; one-species 2D anomalous fit; models are the 13 tier-5/8 checkpoints):
- **No false alarms.** On the clean control, all models flag 0.0% and τ_D is unchanged at 36.0 µs (D ≈ 313 µm²/s).
- **Artifact data, uncorrected.** τ_D median 7.45 ms.
- **Artifact data, corrected.** About 9% of each trace is removed. τ_D medians:

  | arm | τ_D median |
  |---|---|
  | game | 117 µs |
  | fixed_aug_feas | 148 µs |
  | baseline | 163 µs |

  Only 1–2% of corrected recordings fall in the clean 5–95% range.
- **Seed level** (median |log(τ_D/τ_clean)| per seed):

  | arm | per-seed score |
  |---|---|
  | game | 1.21 ± 0.22 |
  | fixed_aug_feas | 1.44 ± 0.15 |
  | baseline | 1.50 ± 0.19 |

  Exact permutation test, game vs fixed_aug_feas: p = 0.12. That is a trend only. (A file-level Wilcoxon gives p ≈ 1e-66 but ignores seed variance; don't use it.)
- **Caveat that invalidates the absolute τ_D numbers.** On 100% of corrected artifact recordings, the anomalous exponent sits at its lower bound (α = 0.6). The one-species model is absorbing a residual slow component (dim DiO-LUVs, expected τ_D ≈ 3 ms). The v2 run adds a two-species fit (fast dye + slow component) and a threshold sweep (0.5 / 0.2 / 0.1).

**v2 results** (`results/realdata/report_v2.csv`; thresholds 0.5 / 0.2 / 0.1; one- and two-species fits; 2026-12-04):

**1. Clean control.** Every model and threshold flags 0.0%.
- one-species τ_D = 36.0 µs;
- two-species fast component = 32.7 µs, with a_fast = 0.91 and a slow term pinned at 0.3 ms (2D-model / triplet residue; identical for every arm, so comparisons stay consistent).

**2. Two-species fit (dye component), corrected vs clean 32.7 µs.**

| | uncorrected | threshold 0.5 | threshold 0.1 |
|---|---|---|---|
| dye τ | 74 µs | 45.9–46.4 µs | 44.1–44.6 µs |
| a_fast | 0.19 | 0.68–0.70 | 0.71–0.75 |

- Correction removes about 60% of the log-bias (0.82 → 0.30–0.35).
- A slow component (vesicles) remains at 25–30% amplitude.
- No arm differs (p ≥ 0.3).

**3. One-species fit.**
- Lower thresholds help every arm. For fixed_aug_feas, median |log ratio| goes 1.41 → 1.06 → 0.87 at 0.5 / 0.2 / 0.1.
- The game is lower at every threshold (1.18 / 0.87 / 0.68; seed p ≈ 0.11–0.13).
- **But the game also removes more data** (9.7 / 11.3 / 12.5% vs 8.7 / 10.1 / 11.2%). Interpolated at matched removal (10% and 11%), the game is not better:
  - one-species: 1.149 vs 1.117 (p = 0.46);
  - two-species: 0.334 vs 0.328 (p = 0.11).
- The apparent real-data advantage is flagging sensitivity, not better localisation.

**4. Interpretation.** The residual bias is under-segmented dim vesicle signal:
- every model improves monotonically as more is cut;
- a_fast stays below 0.75.

This matches the earlier finding that Seltmann-style labels (unscaled cluster > 0.04) don't cover artifact tails. Next lever: train with tail-covering (physical) labels.

**Real-data verdict.**
- The U-Net correction works: zero false positives; uncorrected 7.45 ms → ~45 µs dye component.
- It is incomplete.
- The game's simulated worst-case gain does **not** carry over as a real-data advantage at matched removal.

## Tier 9: physical (tail-covering) labels (2026-12-04)

Same three arms as tier 8 (baseline, fixed_aug_feas, LP game), trained with `--label physical` (artifact > 0.5·σ_noise), 3 seeds each. Logs: `results-ep` branch, `tier9_logs.tgz`, `tier9_real.tgz`. Tables: `results/realdata/report_tier9_vs_v2.csv` (arm × threshold) and `report_tier9_vs_v2_seeds.csv` (per seed).

**Simulated (physical-label test sets, final ckpt, `scripts/compare.py`).**
- ID Dice tied (0.870–0.873).
- fixed_aug_feas is best: worst catalogue 0.729, worst held-out 0.782, held-out mean 0.844.
- Game: worst catalogue 0.748 ± 0.018 (slightly above fixed_aug_feas), but worst held-out 0.741 and held-out mean 0.826. Paired bootstrap game − fixed_aug_feas: catalogue −0.010 [−0.016, −0.004], held-out −0.019 [−0.028, −0.011].
- **Under physical labels the game's tier-8 worst-case advantage disappears.** The tier-8 gain is specific to Seltmann labels.

**Real data (864 `.ptu`, same traces and fits as v2; clean reference 2sp τ = 32.7 µs, a_fast 0.913; 1sp τ = 36.0 µs).**

| model (labels) | thr | removed | 2sp |log ratio| | a_fast | 2sp τ (µs) | 1sp |log ratio| |
|---|---|---|---|---|---|---|
| uncorrected | — | 0 | 0.864 | 0.19 | — | 5.33 |
| best Seltmann (game) | 0.1 | 12.5% | 0.301 | 0.75 | 44.2 | 0.71 |
| physical baseline | 0.1 | 19.1% | 0.253 | 0.80 | 42.1 | 0.37 |
| physical game | 0.1 | 19.9% | 0.256 | 0.81 | 42.3 | 0.26 |
| **physical fixed_aug_feas** | 0.1 | 31.2% | **0.196** | **0.88** | 39.8 | **0.14** |

- Clean control: ≤ 0.07% of bins flagged by any physical model at any threshold, so still effectively no false positives.
- Physical fixed_aug_feas vs the best Seltmann setting (game @ 0.1), seed level: 2sp error 0.196 vs 0.301, exact permutation p = 0.018 (3 vs 5 seeds).
- Physical game vs physical fixed_aug_feas @ 0.1: 0.256 vs 0.196, p = 0.10 (the smallest p possible with 3 vs 3 seeds).
- **Matched removal, within file.** Per artifact file, Δerror (physical − Seltmann, same arm) regressed on Δremoved:
  - game (physical @0.5 vs Seltmann @0.1, mean Δremoved +1.6 pp, 251 files matched within 2 pp): median Δ(2sp error) +0.002; intercept +0.009 [+0.006, +0.012];
  - baseline: intercept +0.031 [+0.023, +0.040];
  - fixed_aug_feas: intercept +0.042 [+0.020, +0.070] (an extrapolation: only 2 files matched within 2 pp).
  - So at equal removal, physical-label masks are **not** better placed than Seltmann masks. The real-data gain comes from flagging more (the tails), which Seltmann-label models cannot do by lowering the threshold (they top out at ~11–12%).

**Tier-9 verdict.**
- Physical labels move the real-data operating point substantially (2sp error 0.30 → 0.20, a_fast 0.75 → 0.88, clean 0.91) with no clean false positives. This is the best real-data result so far.
- The mechanism is coverage, not better localisation. Untested control: dilate Seltmann masks to the same removal fraction.
- The game adds nothing under physical labels, in simulation or on real data. fixed_aug_feas is the arm to use.

## Tier 10: downstream-payoff game (pre-registered 2026-12-15, before any run)

**Why.** Under physical labels the Dice-payoff game lost to uniform augmentation (tier 9). On real data, what limits the correction is artifact signal that survives cut-and-stitch, not segmentation Dice. So the attacker is now scored by downstream damage (`fcsr/payoff.py`, `--payoff`):
- `resid`: the share of the stitched trace's variance that is still artifact, Var_kept(art) / Var_kept(x), with kept = p < 0.5.
- `tau`: |log(τ_D corrected / τ_D molecules-only)|, clipped at 2; one-species fit on full-length traces of molecule groups with τ_D ≥ 3 ms.
- Both are divided by the catalogue's current maximum at each solve, so they stay O(1) against the plausibility cost. The QPSO oracle uses the same payoff and scale.

Everything else is identical to tier 9 (physical labels, LP follower, oracle every 5 epochs, same budget).

**Runs (14).** game_resid and game_tau × seeds 0–4, plus seeds 3–4 of fixed_aug_feas and the Dice game, so every comparison is 5 vs 5 seeds. Control: mask dilation (±5/15/40 ms) of the Seltmann-label fixed_aug_feas masks at threshold 0.1, seeds 0–4.

**Primary endpoint.** Real data, two-species dye-τ error (median |log ratio| vs the clean 32.7 µs) per seed at threshold 0.1: game_resid vs physical fixed_aug_feas, exact two-sided permutation test over seeds (α = 0.05).

**Co-primary.** The same comparison at matched removal: per file, Δerror regressed on Δremoved; the intercept's 95% bootstrap CI must exclude 0 in the game's favour.

**Secondary.**
- game_tau on the same two endpoints;
- simulated worst held-out Dice vs fixed_aug_feas (5 vs 5);
- dilation control: does a widened Seltmann mask match physical fixed_aug_feas at equal removal?

**Decision rule.**
- If game_resid wins on both primary endpoints, the FCS application gets a positive game result.
- If it wins only on the unmatched endpoint, it is coverage again and the claim is dropped.
- If neither, the game claim for the FCS application is dropped and tier 10 is reported as a negative result.

### Tier 10 results (2026-12-15): downstream-payoff game fails its pre-registered test

All 14 runs completed. Comparisons are 5 vs 5 seeds unless noted. Tables: `results/realdata/report_tier10_realdata.csv` (arm × threshold), `report_tier10_realdata_seeds.csv`, `report_tier10_matched_removal.csv`.

**Primary endpoint (real data, 2sp dye-τ error, threshold 0.1, vs physical fixed_aug_feas 0.205 ± 0.025):**
- game_resid 0.179 ± 0.040: diff −0.026, exact p = 0.24, **not significant**.
- game_tau 0.253 ± 0.028: diff +0.048, p = 0.024, significantly **worse**.
- Dice game 0.253 ± 0.015: diff +0.048, p = 0.024, significantly **worse**.

**Co-primary (matched removal).** game_resid removes more data: 36% vs 29% at threshold 0.1.
- **Seed level:** interpolated per seed at equal removal (22 / 25 / 28%), game_resid − fixed_aug_feas = +0.007 / +0.009 / −0.008 (p = 0.20 / 0.07 / 0.40). No difference.
- **File level, pre-registered pairing (both at 0.1):** intercept −0.002 [−0.008, +0.004]. No difference.
- **File level, best-matched pairings** (game_resid@0.5 vs fixed_aug_feas@0.2, mean Δremoved −0.2 pp, 284 files within 2 pp): −0.017 [−0.019, −0.015]. This is a small within-file edge (about 1.7% in τ), chosen after the fact, and it doesn't survive at seed level. Not counted.

**Decision (by the pre-registered rule).** game_resid "wins" only without matching removal, so it is coverage again. **The game claim for the FCS application is dropped.**

**Simulated data (physical-label test sets, 5 seeds).** Both downstream games are worse than fixed_aug_feas:
- game_resid: held-out −0.092 [−0.111, −0.073], worst held-out 0.470 vs 0.780, bleach Dice 0.49 vs 0.73.
- game_tau: held-out −0.043 [−0.058, −0.029].
- Dice game (5 seeds now): held-out −0.020 [−0.028, −0.012].

Late attacker mass (last 40 solves, mean over seeds):
- resid: bright 0.38, oracle 0.24, dim 0.20, multi 0.15, and **no bleach**.
- tau: oracle 0.78, dim_bleach 0.17.

The residual-variance payoff points the attacker at bright and dense clusters and abandons bleaching, so the defender loses its bleach robustness.

**Dilation control (Seltmann-label fixed_aug_feas masks widened ±5/15/40 ms, threshold 0.1, 5 seeds).**
- Removal 19 / 29 / 45%, 2sp error 0.287 / 0.273 / 0.260, all worse than physical fixed_aug_feas (0.205 at 29%).
- At matched removal per file: widened masks +0.046 [+0.043, +0.050] (±5 ms vs physical@0.5) and +0.075 [+0.072, +0.079] (±15 ms vs physical@0.1).
- **So physical labels are better than naively widening a Seltmann mask.** This refines the tier-9 reading: within the removal range Seltmann models can reach, the placement is equivalent, but getting to tail coverage needs the physical labels; dilation does not.

**Overall FCS verdict after tiers 8–10.**
- Best real-data pipeline: physical labels + uniform catalogue augmentation (fixed_aug_feas) at threshold 0.1. Dye τ 40.1 µs vs clean 32.7 µs, error 0.205 (uncorrected 0.864, best Seltmann-label 0.301), a_fast 0.87 vs clean 0.91, clean recordings ≤ 0.03% flagged.
- Game result that stands: Seltmann labels, simulated worst case (+0.058 / +0.072, p = 0.007, tier 8).
- No game variant (Dice, resid, tau payoff; LP or MFG follower) beats uniform augmentation on real data or under physical labels.
