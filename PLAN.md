# Robust FCS peak-artifact segmentation: plan and kill criteria

Baseline: Seltmann et al. (2024), the fluotracify 1D U-Net. Guide: note.txt. Written 2026-12-01, before any experiment was run.

## 1. What the inputs can actually be used for

| Input | Reusable for FCS? | Use |
|---|---|---|
| `qpso.py` (batched QPSO / Laughlin-QPSO / PSO) | Yes. Generic numpy, `payoff_fn(B,P,D)->(B,P)` contract | Gradient-free **oracle** that searches the continuous artifact-parameter space for templates the catalogue lacks (double oracle) |
| `mfg.py` CesaroTracker | Yes | Convergence diagnostic for the game loop |
| `shield.py` patterns (TRADES consistency, curriculum, collapse-aware model selection) | Yes, as patterns | Model selection uses mean(clean, worst-template) val quality, so a run that loses clean performance can't be selected |
| `priors.py`, `latent_bridge.py`, `samplers.py` (BLOSUM, contact graph, Morse/X1 samplers) | **No**. Protein-specific | Not used |
| Latent-space attacks (`latent_pgd`, latent QPSO) | **No**, by design | A perturbation of U-Net activations has no physical meaning in FCS, and it would make the labels undefined |
| Pontryagin / MFG / Hamiltonian docx | Background theory | No code. The game here is a finite-catalogue Stackelberg game, not a differential game |

**Main design decision.** The attacker acts in the **physical artifact space**: cluster group, brightness scale, plus nuisances (shot noise, bleaching, dropout, brightness drift). The molecule trace and the cluster trace are simulated separately, and intensity is additive, so any artifact the attacker picks can be put together exactly as `mol + scale·clust`, with exact labels. This is the "operational connection" the note's reviewer asks for: every action the attacker takes is a physically plausible artifact.

## 2. Corrections to the note

1. **The note's LP is optimistic, not pessimistic.** `min_y Σ y_j D_ij`, with D = defender *loss*, breaks ties in the defender's favour. A pessimistic follower maximises the defender's loss over the ε-best-response set: `max_y y·D  s.t. y·A ≥ max_k A_k − ε_A, y ∈ Δ`. Implemented that way.
2. The certificate covers the **restricted** game only. The QPSO oracle measures how far it is from the continuous game: the **oracle gap** = best QPSO-found loss − best catalogue loss. That number gets reported; it is not hidden.

## 3. Environment constraints (this workspace)

- No GPU, 2 CPUs, and no Zenodo access (the proxy blocks it). Seltmann's simulation is re-implemented from the paper's Methods instead. Check: the simulated τ_D values match the paper's table exactly (163.35 / 140.89 / … / 0.23 ms).
- PyTorch port of the U-Net, because the adversarial code is PyTorch. CPU-scale pilot: `first_filters=16`, training on random 4096-point crops, evaluation on full 16384-point traces. Full-width runs (`first_filters=64`) belong on the GPU cluster.

## 4. Experimental arms (Phase 1–2, classical)

| Arm | Training distribution |
|---|---|
| `baseline` | Seltmann distribution: 3 cluster groups, scale 5000–10000, no nuisances |
| `fixed_aug` | Uniform mixture over the whole artifact catalogue (same support as the game) |
| `game` | (1−λ)·Seltmann + λ·pessimistic-LP mixed strategy over the catalogue, re-solved every epoch; QPSO oracle can add templates |

Evaluation: (a) ID test (Seltmann distribution); (b) **catalogue** shifts; (c) **held-out** shifts that are outside the catalogue (cluster physics D=3 and D=0.003, which were never simulated for training; and harder nuisance levels). Metrics: Dice, prec@0.5, sens@0.5 (Seltmann's selection criterion, both >0.85), and downstream: τ_D relative error after cut-and-stitch, compared with the clean-trace τ_D.

Split by simulated sample (molecule trace and cluster trace separately), never by window.

## 5. Kill criteria (fixed now)

| Observation | Decision |
|---|---|
| `game` ≤ `fixed_aug` within seed noise on worst-case catalogue Dice **and** on held-out shift Dice | Drop the game claim. Paper = "artifact-catalogue augmentation for FCS" |
| `game` beats `fixed_aug` on worst-case catalogue Dice but not on held-out shifts | Claim limited to the restricted game. No generalisation claim |
| `game` loses > 0.02 ID Dice vs `baseline` | Robustness bought with clean accuracy. Report, tune λ, do not hide |
| Oracle gap stays large after double-oracle rounds | Report it. The certificate is too weak for the continuous artifact space |
| Downstream τ_D error does not improve even where Dice does | Dice is the wrong target. Move to downstream-aware loss (note Tier 1 #1) |

Quantum bottleneck (Phase 3) starts only after Phase 2 gives a stable classical reference. Its decisive control is a matched-parameter MLP bottleneck, run with the same seeds.

## 6. Statistics

≥3 seeds in the pilot (5 on the cluster). Paired comparisons on the same test traces. Mean ± std plus a paired bootstrap 95% CI on the difference.
