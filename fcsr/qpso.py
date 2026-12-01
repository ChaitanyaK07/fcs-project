"""
QPSO optimizer family, ported from the malware binary pipeline
(`malware_pipeline/attacks/latent_swarm.py`) and re-engineered for the protein
stability domain.

Differences from the source implementation:

* **Batched**: every optimizer works on a batch of B independent attack
  problems at once, particles shaped (B, P, D). In the malware pipeline each
  sample was attacked independently; here a training batch of patches is
  attacked with one vectorized swarm, which keeps the inner loop affordable.
* **Per-dimension budgets**: the bound is a (B, D) array rather than a scalar,
  so the physics priors (BLOSUM substitution depth, spatial decay, contact
  graph) can allocate perturbation budget per residue. See
  pia.adversarial.latent_bridge.budget_field.
* **Early stopping per sample**: finished problems are masked out so easy
  samples stop spending queries once they cross the success threshold.

The fitness contract is identical to the malware pipeline: `payoff_fn` maps
(B, P, D) -> (B, P), higher is better; an attack "succeeds" on a sample when
the payoff crosses `success_threshold` (default 0, i.e. the adversarial loss
exceeds the clean loss).

Optimizers:
    empso          classic PSO with inertia weight (ablation baseline)
    vanilla_qpso   quantum-behaved PSO, uniform contraction (Sun et al.)
    laughlin_qpso  QHO-eigenstate contraction: draws step lengths from the
                   squared modulus of harmonic-oscillator eigenstates
                   n in {1, 3, 5} cycled per iteration, with beta-annealing.
                   This is the strongest variant in the malware paper
                   (59.7% ASR at 1304 mean queries vs 51.3%/2500 for PSO).
    hybrid_qpso    Laughlin core + DE + EDA mutation rounds
    bandit_qpso    UCB1 arm choice between Laughlin and double-well updates
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
from scipy.special import eval_hermite

Bound = Union[float, np.ndarray]          # scalar or (B, D)


# ── QHO eigenstate tables ──────────────────────────────────────────────────

def qho_inverse_cdfs(ns: Sequence[int] = (1, 3, 5),
                     grid_points: int = 2000, lim: float = 8.0) -> Dict[int, interp1d]:
    """Inverse-CDF tables of |psi_n|^2 for the 1-D harmonic oscillator.

    Same construction as `_precompute_laughlin_tables` in the malware
    pipeline: psi_n(x) = H_n(x) exp(-x^2/2), normalized, then inverted by
    linear interpolation of the cumulative distribution.
    """
    grid = np.linspace(-lim, lim, grid_points)
    tables: Dict[int, interp1d] = {}
    for n in ns:
        psi = eval_hermite(n, grid) * np.exp(-0.5 * grid ** 2)
        q = psi ** 2
        tot = trapezoid(q, grid)
        if tot < 1e-30:
            raise ValueError(f"degenerate QHO density for n={n}")
        q = q / tot
        F = np.cumsum(q) * (grid[1] - grid[0])
        F /= F[-1]
        tables[n] = interp1d(np.concatenate([[0.0], F]),
                             np.concatenate([[grid[0]], grid]),
                             kind="linear", bounds_error=False,
                             fill_value=(grid[0], grid[-1]))
    return tables


def _as_bound(bound: Bound, B: int, D: int) -> np.ndarray:
    if np.isscalar(bound):
        return np.full((B, D), float(bound), np.float32)
    bound = np.asarray(bound, np.float32)
    if bound.shape == (D,):
        return np.broadcast_to(bound, (B, D)).copy()
    if bound.shape != (B, D):
        raise ValueError(f"bound shape {bound.shape} incompatible with ({B},{D})")
    return bound


# ── Base class ─────────────────────────────────────────────────────────────

class BatchQPSO:
    """Batched swarm optimizer. Subclasses implement `_swarm_step`."""

    name = "base"

    def __init__(self, dim: int, particles: int = 16, iters: int = 10,
                 success_threshold: float = 0.0, seed: Optional[int] = None):
        self.dim = int(dim)
        self.particles = int(particles)
        self.iters = int(iters)
        self.success_threshold = float(success_threshold)
        self.rng = np.random.default_rng(seed)
        self.last_query_count = 0
        self.history: list = []

    def _reset(self):
        """Per-call state reset hook (velocities, arm books)."""
        pass

    def optimize_batch(self, payoff_fn: Callable[[np.ndarray], np.ndarray],
                       bound: Bound, init: Optional[np.ndarray] = None,
                       batch: Optional[int] = None
                       ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        payoff_fn : (B, P, D) -> (B, P); higher is better.
        bound     : scalar or (B, D) box half-widths (per-dimension budgets).
        init      : optional (B, P, D) particle initialization (e.g. draws
                    from a structural sampler); defaults to uniform in the box.
        batch     : number of attack problems B; required when init is None.

        Returns (gbest (B, D), gbest_val (B,), info).
        """
        if init is not None:
            B, P, D = init.shape
        elif batch is not None:
            B, P, D = int(batch), self.particles, self.dim
        else:
            raise ValueError("provide init or batch size")
        bound_bd = _as_bound(bound, B, D)
        self._reset()
        if init is None:
            x = self.rng.uniform(-1.0, 1.0, (B, P, D)).astype(np.float32) \
                * bound_bd[:, None, :]
        else:
            x = np.clip(np.asarray(init, np.float32),
                        -bound_bd[:, None, :], bound_bd[:, None, :])

        pbest = x.copy()
        vals = np.asarray(payoff_fn(x), np.float32)
        self.last_query_count = B * P
        f_pbest = vals.copy()
        i_best = vals.argmax(1)
        gbest = x[np.arange(B), i_best].copy()
        gbest_val = vals.max(1)
        active = gbest_val <= self.success_threshold

        self.history = [float(np.mean(np.where(active, gbest_val, 0.0)))]
        for t in range(self.iters):
            if not active.any():
                break
            x = self._swarm_step(t, x, pbest, f_pbest, gbest, gbest_val,
                                 bound_bd, active)
            x = np.asarray(x, np.float32)
            x = np.clip(x, -bound_bd[:, None, :], bound_bd[:, None, :])
            vals = np.asarray(payoff_fn(x), np.float32)
            self.last_query_count += int(active.sum()) * P

            better_p = vals > f_pbest
            f_pbest = np.where(better_p, vals, f_pbest)
            rows, cols = np.where(better_p)
            pbest[rows, cols] = x[rows, cols]

            better_g = vals.max(1) > gbest_val
            gb = vals.argmax(1)
            gbest = np.where(better_g[:, None], x[np.arange(B), gb], gbest)
            gbest_val = np.where(better_g, vals.max(1), gbest_val)
            active = gbest_val <= self.success_threshold
            self.history.append(float(gbest_val[gbest_val > -1e30].mean()))

        info = {
            "name": self.name,
            "queries": self.last_query_count,
            "n_success": int((gbest_val > self.success_threshold).sum()),
            "gbest_val": gbest_val,
            "history": self.history,
            "final_swarm": x,
        }
        return gbest, gbest_val, info

    # -- subclass hook -------------------------------------------------------
    def _swarm_step(self, t, x, pbest, f_pbest, gbest, gbest_val, bound, active):
        raise NotImplementedError


# ── Optimizers ─────────────────────────────────────────────────────────────

class BatchEMPSO(BatchQPSO):
    """Classic PSO with inertia weight (ablation baseline)."""

    name = "empso"

    def __init__(self, *a, w: float = 0.5, c1: float = 1.5, c2: float = 1.5,
                 **kw):
        super().__init__(*a, **kw)
        self.w, self.c1, self.c2 = w, c1, c2
        self._vel = None

    def _reset(self):
        self._vel = None

    def _swarm_step(self, t, x, pbest, f_pbest, gbest, gbest_val, bound, active):
        B, P, D = x.shape
        if self._vel is None or self._vel.shape != x.shape:
            self._vel = np.zeros_like(x)
        r1 = self.rng.uniform(0, 1, (B, P, D)).astype(np.float32)
        r2 = self.rng.uniform(0, 1, (B, P, D)).astype(np.float32)
        self._vel = (self.w * self._vel
                     + self.c1 * r1 * (pbest - x)
                     + self.c2 * r2 * (gbest[:, None, :] - x))
        step = self._vel.copy()
        step[~active] = 0.0
        return x + step


class BatchVanillaQPSO(BatchQPSO):
    """Quantum-behaved PSO: particles jump through a QHO-like potential well
    centred between pbest and gbest (Sun et al. 2004), uniform contraction."""

    name = "vanilla_qpso"

    def _swarm_step(self, t, x, pbest, f_pbest, gbest, gbest_val, bound, active):
        B, P, D = x.shape
        beta = 1.0 - 0.5 * t / max(self.iters - 1, 1)
        mbest = pbest.mean(1)                                  # (B, D)
        phi = self.rng.uniform(0, 1, (B, P, 1)).astype(np.float32)
        p_loc = phi * pbest + (1 - phi) * gbest[:, None, :]
        u = np.clip(self.rng.uniform(0, 1, (B, P, D)), 1e-7, 1.0).astype(np.float32)
        L = beta * np.abs(mbest[:, None, :] - x)
        sign = np.where(self.rng.uniform(0, 1, (B, P, 1)) > 0.5, 1.0, -1.0)
        new = p_loc + sign * L * np.log(1.0 / u)
        return np.where(active[:, None, None], new, x)


class BatchLaughlinQPSO(BatchQPSO):
    """Laughlin-QPSO: the contraction length is drawn from QHO eigenstate
    densities |psi_n|^2 with n cycled over {1, 3, 5} (multimodal shell
    structure) instead of the uniform/exponential law of vanilla QPSO.
    Direct port of `LaughlinQPSO.optimize` from the malware pipeline,
    batched and with per-dimension budgets."""

    name = "laughlin_qpso"

    def __init__(self, *a, ns_cycle: Sequence[int] = (1, 3, 5),
                 use_beta_anneal: bool = True, grid_points: int = 2000, **kw):
        super().__init__(*a, **kw)
        self.ns_cycle = list(ns_cycle)
        self.use_beta_anneal = use_beta_anneal
        self.tables = qho_inverse_cdfs(tuple(self.ns_cycle), grid_points)

    def _swarm_step(self, t, x, pbest, f_pbest, gbest, gbest_val, bound, active):
        B, P, D = x.shape
        if self.use_beta_anneal:
            beta = 1.0 - 0.5 * (t + 1) / self.iters
        else:
            beta = 1.0
        c = pbest.mean(1)                                      # (B, D)
        n = self.ns_cycle[t % len(self.ns_cycle)]
        inv_f = self.tables[n]
        phi = self.rng.uniform(0, 1, (B, P, 1)).astype(np.float32)
        p_loc = phi * pbest + (1 - phi) * gbest[:, None, :]
        L = np.maximum(2.0 * np.abs(c[:, None, :] - x), 1e-12) / n
        u = self.rng.uniform(0, 1, (B, P, D)).astype(np.float32)
        xi = np.asarray(inv_f(u), np.float32)
        signs = np.where(self.rng.uniform(0, 1, (B, P, D)) < 0.5, 1.0, -1.0)
        new = p_loc + signs * beta * L * xi
        return np.where(active[:, None, None], new, x)


class BatchHybridQPSO(BatchQPSO):
    """Laughlin core + DE + EDA mutation rounds (port of HybridLaughlinAttack)."""

    name = "hybrid_qpso"

    def __init__(self, *a, de_prob: float = 0.2, eda_prob: float = 0.1,
                 ns_cycle: Sequence[int] = (1, 3, 5), **kw):
        super().__init__(*a, **kw)
        self.de_prob, self.eda_prob = de_prob, eda_prob
        self.tables = qho_inverse_cdfs(tuple(ns_cycle))
        self.ns_cycle = list(ns_cycle)

    def _swarm_step(self, t, x, pbest, f_pbest, gbest, gbest_val, bound, active):
        B, P, D = x.shape
        r = self.rng.uniform()
        if r < self.de_prob:                                    # DE/rand/1
            idx = self.rng.integers(0, P, (B, 3))
            rows = np.arange(B)
            a_ = pbest[rows, idx[:, 0]]
            b_ = pbest[rows, idx[:, 1]]
            c_ = pbest[rows, idx[:, 2]]
            mutant = a_ + 0.5 * (b_ - c_)
            mask = self.rng.uniform(0, 1, (B, P, D)) < 0.7
            return np.where(mask, mutant[:, None, :], x)
        if r < self.de_prob + self.eda_prob:                    # EDA round
            k = max(1, P // 5)
            top = np.argsort(-f_pbest, axis=1)[:, :k]
            sel = np.take_along_axis(pbest, top[:, :, None], axis=1)
            mu = sel.mean(1)
            sigma = sel.std(1) + 1e-6
            return mu[:, None, :] + sigma[:, None, :] * self.rng.standard_normal(
                (B, P, D)).astype(np.float32)
        # Laughlin QPSO round
        beta = 1.0 - 0.5 * t / max(self.iters - 1, 1)
        n = self.ns_cycle[t % len(self.ns_cycle)]
        inv_f = self.tables[n]
        phi = self.rng.uniform(0, 1, (B, P, 1)).astype(np.float32)
        p_loc = phi * pbest + (1 - phi) * gbest[:, None, :]
        u = self.rng.uniform(0, 1, (B, P, D)).astype(np.float32)
        xi = np.asarray(inv_f(u), np.float32)
        L = beta * np.abs(pbest.mean(1)[:, None, :] - x) / n
        sign = np.where(self.rng.uniform(0, 1, (B, P, 1)) > 0.5, 1.0, -1.0)
        return np.where(active[:, None, None], p_loc + sign * L * xi, x)


class BatchBanditQPSO(BatchQPSO):
    """UCB1 between a Laughlin arm and a double-well (Laplace) arm
    (port of BanditLatentAttack), now with per-sample arm books."""

    name = "bandit_qpso"

    def __init__(self, *a, ns_cycle: Sequence[int] = (1, 3, 5), **kw):
        super().__init__(*a, **kw)
        self.tables = qho_inverse_cdfs(tuple(ns_cycle))
        self.ns_cycle = list(ns_cycle)
        self._counts = None
        self._values = None

    def _reset(self):
        self._counts = None
        self._values = None
        self._prev_val = None
        self._prev_arm = None

    def _swarm_step(self, t, x, pbest, f_pbest, gbest, gbest_val, bound, active):
        B, P, D = x.shape
        if self._counts is None:
            self._counts = np.zeros((B, 2))
            self._values = np.zeros((B, 2))
        late = t > self.iters * 0.5
        ucb = self._values + 2.0 * np.sqrt(
            np.log(t + 2) / np.maximum(self._counts, 1e-6))
        arm = np.where(late & (self.rng.uniform(0, 1, B) < 0.8), 1,
                       np.where(self._counts[:, 0] == 0, 0,
                                np.where(self._counts[:, 1] == 0, 1,
                                         ucb.argmax(1))))
        # Credit the PREVIOUS round's improvement to the arm that produced it.
        if self._prev_arm is not None and self._prev_val is not None:
            reward = np.clip(gbest_val - self._prev_val, 0, None) + np.where(
                gbest_val > self.success_threshold, 5.0, 0.0)
            for a in (0, 1):
                m = self._prev_arm == a
                if m.any():
                    self._counts[m, a] += 1
                    self._values[m, a] += (reward[m] - self._values[m, a]) / \
                        self._counts[m, a]
        self._prev_arm = arm.copy()
        self._prev_val = gbest_val.copy()

        phi = self.rng.uniform(0, 1, (B, P, 1)).astype(np.float32)
        p_loc = phi * pbest + (1 - phi) * gbest[:, None, :]
        mbest = pbest.mean(1)
        beta = 0.8 * (1 - t / self.iters) + 0.2
        if_u = self.rng.uniform(0, 1, (B, P, D)).astype(np.float32)
        cyc = t % len(self.ns_cycle)
        laugh_n = self.ns_cycle[cyc]
        xi_l = np.asarray(self.tables[laugh_n](if_u), np.float32)
        # contraction width follows the source implementation: 2/(cycle_idx+1)
        L_l = (2.0 / (cyc + 1)) * np.abs(mbest[:, None, :] - x)
        xi_w = np.where(if_u < 0.5, np.log(2 * if_u + 1e-7),
                        -np.log(2 * (1 - if_u) + 1e-7))
        L_w = np.abs(mbest[:, None, :] - x)
        is_l = (arm == 0)[:, None, None]
        xi = np.where(is_l, xi_l, xi_w)
        L = np.where(is_l, L_l, L_w)
        sign = np.where(self.rng.uniform(0, 1, (B, P, D)) < 0.5, 1.0, -1.0)
        new = p_loc + sign * beta * L * xi
        return np.where(active[:, None, None], new, x)


# ── Registry ───────────────────────────────────────────────────────────────

QPSO_VARIANTS = {
    "empso": BatchEMPSO,
    "vanilla_qpso": BatchVanillaQPSO,
    "laughlin_qpso": BatchLaughlinQPSO,
    "hybrid_qpso": BatchHybridQPSO,
    "bandit_qpso": BatchBanditQPSO,
}

# Ablation variants, mirroring make_ablation_optimizer in the malware pipeline.
ABLATION_VARIANTS = {
    "pso_gaussian": lambda d, p, it, thr: BatchEMPSO(d, p, it, thr),
    "qpso_uniform": lambda d, p, it, thr: BatchVanillaQPSO(d, p, it, thr),
    "laughlin_n1": lambda d, p, it, thr: BatchLaughlinQPSO(d, p, it, thr, ns_cycle=(1,)),
    "laughlin_n3": lambda d, p, it, thr: BatchLaughlinQPSO(d, p, it, thr, ns_cycle=(3,)),
    "laughlin_cyclic_no_anneal": lambda d, p, it, thr: BatchLaughlinQPSO(
        d, p, it, thr, use_beta_anneal=False),
    "laughlin_full": lambda d, p, it, thr: BatchLaughlinQPSO(d, p, it, thr),
}


def make_qpso(name: str, dim: int, particles: int = 16, iters: int = 10,
              success_threshold: float = 0.0, seed: Optional[int] = None,
              **kw) -> BatchQPSO:
    if name not in QPSO_VARIANTS:
        raise ValueError(f"unknown QPSO variant {name!r}; "
                         f"choose from {sorted(QPSO_VARIANTS)}")
    return QPSO_VARIANTS[name](dim, particles=particles, iters=iters,
                               success_threshold=success_threshold,
                               seed=seed, **kw)
