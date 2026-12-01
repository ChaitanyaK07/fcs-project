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

## E3: real FCS loop (GPU, tiers 5–6, in progress)

**Prediction from the calibrated MFG (before any GPU result), from `results/e1/fcs_dominance.json`:**

| κ | EPs at τ = | dominant? |
|---|---|---|
| 0.1 | 0.007, 0.020, 0.027, 0.051, 0.064, 0.089 | none |
| 0.05 | 0.033, 0.079, 0.108, 0.183, 0.229 | none |
| 0.02 | 0.015 | no |

The slowest mode is the defender's own relaxation (φ ≈ 0.04 per solve). So the theory predicts:
- the real loop's slowest mode stays real (non-oscillatory) across the τ sweep;
- EP-driven regime changes appear only in faster modes;
- the defender's convergence and robustness vary monotonically with τ, with no special τ_EP.

**Caveat:** the calibration is weak (R² = 0.045), so this is a falsifiable prediction, not a result.

**GPU arms:**
- Tier 5: κ = 0.5 with τ ∈ {0.01, 0.03, 0.1, 0.3}, Otto (0.01↔0.3), anneal, plus v4 references.
- Tier 6: κ = 0.1 with τ ∈ {0.005, 0.02, 0.05, 0.1}, spanning the predicted EPs.

**Analysis:** `experiments/e3_analyze.py`. Oscillation counts only if the real loop's slowest mode is complex and beats a time-shuffled surrogate. On a short CPU smoke run, the surrogate is complex 88% of the time, so a large noise floor is expected.
