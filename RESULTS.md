# Pilot results (2026-12-01, CPU scale, 3 seeds per arm)

Setup: U-Net ff=16, max 128 filters, 5 levels, GroupNorm. 12 epochs × 80 steps × batch 12 on 2048-point crops. Evaluation on full 16384-point test traces that every method shares (`data/testsets.pkl`), using the **final** checkpoint (no model selection). Raw output: `runs/compare_final.txt`.

## Sanity checks

- Simulator: theoretical τ_D matches Seltmann's table. Fitted τ_D on clean traces recovers it (e.g. 163.4 → 162.6 ms, 11.27 → 10.92 ms, 1.13 → 1.10 ms).
- The baseline reaches Seltmann's acceptance band on the ID test: prec@0.5 0.98–0.99, sens@0.5 0.84–0.88.
- Non-learned robust-scaling threshold (tuned on validation): ID Dice 0.546.

## Main table (Dice, mean ± std over 3 seeds)

| Arm | ID | Catalogue mean | Catalogue worst | Held-out mean | Held-out worst |
|---|---|---|---|---|---|
| baseline (Seltmann distribution) | **0.919±0.014** | 0.741±0.042 | 0.352±0.139 | 0.751±0.049 | 0.409±0.084 |
| fixed_aug (uniform catalogue, λ=0.5) | 0.903±0.013 | **0.865±0.006** | 0.705±0.087 | **0.817±0.005** | **0.569±0.006** |
| game (pessimistic LP + QPSO oracle, λ=0.5) | 0.876±0.014 | 0.860±0.017 | **0.774±0.012** | 0.790±0.010 | 0.561±0.017 |
| game (λ=0.3, floor 0.02) | 0.890±0.002 | 0.847±0.017 | 0.722±0.086 | 0.794±0.004 | 0.564±0.032 |

Paired bootstrap on per-trace Dice (mean difference [95% CI]):
- fixed_aug − baseline: ID −0.016 [−0.039, +0.002]; catalogue **+0.123** [+0.106, +0.140]; held-out **+0.066** [+0.051, +0.081]
- game − fixed_aug: ID −0.027 [−0.034, −0.020]; catalogue −0.005 [−0.015, +0.005]; held-out −0.026 [−0.036, −0.017]
- game(λ=0.3) − fixed_aug: ID −0.013; catalogue −0.017; held-out −0.023. All CIs exclude 0.

## Kill-criteria outcome (as fixed in PLAN.md)

- **Catalogue augmentation is the real win.** It beats the Seltmann baseline by +0.12 on catalogue shifts and +0.07 on held-out shifts it never saw (faster/slower cluster physics, extreme shot noise). ID cost is −0.016, and that CI includes 0.
- **Game vs fixed_aug → criterion row 2 applies.** The game improves the worst-case catalogue Dice (0.774±0.012 vs 0.705±0.087, with much lower seed variance), which is exactly what it optimises. It does *not* beat fixed_aug on held-out shifts. Any game claim stays limited to the restricted game.
- **Row 3 applies.** At λ=0.5 the game loses 0.043 ID Dice vs baseline. Lowering λ to 0.3 recovers half of that but also removes the worst-case advantage.

## Why the game underperforms (diagnosed from the logs)

1. **The attacker goes to near-undetectable corners.** In the first oracle round, QPSO found templates at the edge of its search box, giving a fresh-evaluated gap of +0.37 to +0.69 over the catalogue. These sit at scale ≈ 100 (a few × the molecule mean) with heavy shot noise. The follower then played that template in 5–8 of 12 epochs. The plausibility cost (~0.1) is far too small compared with loss gaps of ~0.5, so training mass went to artifacts that are essentially label noise. **Fix:** the cost (or the box) has to encode detectability, e.g. an SNR floor.
2. **The follower's response goes stale within an epoch.** Median drift |y_old·D_new − y_new·D_new| was 0.28 in seed 0. The LP is re-solved too rarely. **Fix:** re-solve every k steps, or use the Cesàro-averaged y.
3. **The double oracle converges only partly.** Seed 1: both later rounds found nothing that beat the catalogue (gaps −0.11, −0.13). Seed 2: round 2 found nothing (−0.31), but round 3 did (+0.16). Seed 0: all three rounds added a template. Twelve epochs isn't enough for the catalogue to close.

## Finding that blocks the downstream metric

The τ_D error after cut-and-stitch is about 0.82 **even with the ground-truth mask**. Under my parameterisation, Seltmann's label (unscaled cluster trace > 0.04) leaves cluster tails worth ~75% of the molecule signal outside the mask: 0.04 × 5000–10000 against a molecule mean of ~17. A physically defined mask (artifact contribution > 0.5·std of the molecule signal) brings the error down to 0.12.

So either my intensity units differ from nanosimpy's, or the published labels under-segment for downstream use. The Zenodo CSVs would settle it (compare peak height against baseline level in a few rows). Until then, the downstream columns in `compare_final.txt` are not interpretable, and only the Dice comparisons count.

## Bug found and fixed during the pilot

Per-sample soft Dice is degenerate on crops with empty masks: the loss is ≈1 whatever the model does. In pilot v1 that made the game's payoff measure "fraction of empty crops" (the follower always picked slow clusters, where 50% of crops are empty). Switched to batch-pooled Dice. The v1 runs are archived in `runs_v1_perSampleDice/` and excluded.

## Next steps (ordered)

1. Resolve the intensity/label scale against the Zenodo CSVs. Then retrain all arms with downstream-valid labels.
2. Game v3: detectability-aware plausibility cost, LP re-solved every 10 steps, Cesàro-averaged follower. Rerun against fixed_aug.
3. Full-scale reproduction on the GPU cluster (ff=64, 16384-point inputs, 5 seeds), plus BatchNorm vs GroupNorm.
4. Quantum bottleneck (Phase 3) only after 1–3, with a matched MLP control.

---

# v3 game loop: CPU check (same budget as the pilot, 3 seeds)

Changes from the pilot game, each one aimed at a diagnosed failure:

| Pilot failure | v3 fix |
|---|---|
| The attacker went to near-invisible artifacts (label noise) | Plausibility cost includes `w_vis·(1 − visible fraction)`. A labelled point counts as visible if the artifact contribution is > 1σ of the molecule signal plus shot noise |
| Stale follower (drift 0.28) | Follower is re-solved every 20 leader steps, not once per epoch. It plays the Cesàro average of its LP responses |
| ID loss (−0.043 vs baseline) | λ ramps 0 → 0.5 over 2 epochs. Gradient clipping at 1.0 |
| Oracle winner's curse | Candidates are re-scored on an independent draw before being added (kept from pilot v2) |
| Downstream metric blocked by label scale | New `--label physical` mode; both label modes use identical traces |

Diagnostics, healthy on all seeds:
- Median drift is 0.004–0.010 (pilot: 0.28).
- The follower plays a genuinely mixed strategy, with final entropy 1.36–1.61.
- The oracle closes: once a template has been added, later rounds mostly fail to beat the catalogue. Seed 0 went +0.26 (added) → +0.01 → −0.11. Seed 2 still added a template in round 3, so 12 epochs isn't fully converged.

Dice, final checkpoint (`runs/compare_v3_final.txt`):

| Arm | ID | Catalogue mean | Catalogue worst | Held-out mean | Held-out worst |
|---|---|---|---|---|---|
| v3 fixed_aug | 0.919±0.007 | 0.867±0.007 | 0.692±0.054 | 0.824±0.018 | 0.549±0.015 |
| v3 game | 0.921±0.013 | 0.849±0.032 | 0.616±0.155 | 0.818±0.023 | 0.529±0.051 |

- **v3 game − pilot game:** ID **+0.045** [+0.031, +0.064], held-out **+0.028** [+0.015, +0.041]. The ID penalty is gone: v3 game ID 0.921 vs baseline 0.919.
- **v3 game − v3 fixed_aug, final checkpoint:** ID +0.002 [−0.005, +0.011], catalogue −0.018 [−0.023, −0.012], held-out −0.006 [−0.012, −0.001].
- **v3 game − v3 fixed_aug, best checkpoint** (collapse-aware selection, `runs/compare_v3_best.txt`): ID +0.011 [+0.000, +0.026], catalogue −0.005 [−0.013, +0.003], held-out **+0.015** [+0.007, +0.024].

**Reading this result.** The loop now works: it's stable, has no clean-accuracy cost, and the oracle closes. At CPU scale it is **on par** with uniform catalogue augmentation, not clearly better. It is slightly ahead on held-out shifts with model selection and slightly behind without it. The catalogue deficit is concentrated in vdim, dim_shot and dim_bleach. These are the templates with the highest hand-set structural costs (0.10 / 0.05 / 0.04), so the follower deliberately trains them less than the uniform mix does. That is the cost doing its job, but those hand-set costs now double-charge alongside the measured visibility term. Tier 4 includes `--struct-cost-scale 0` (visibility-only cost) to test this.

The GPU runs (`configs/jobs_tier*.txt`) decide the kill criterion at full scale and 5 seeds.
