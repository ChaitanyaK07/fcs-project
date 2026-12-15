"""
Restricted Stackelberg game over a finite physical-artifact catalogue.

Leader   : U-Net parameters theta (gradient steps).
Follower : mixed strategy y over catalogue templates {E_j}.
D_j      : defender loss under template j, measured on a frozen probe set
           (common random numbers, so changes in D reflect the model, not the draw).
c_j      : plausibility cost = structural cost + w_vis * (1 - visible fraction).
           The visibility term charges the attacker for labels the defender
           cannot see (pilot failure mode: QPSO drove the attacker to
           near-invisible, label-noise artifacts).
A_j      : attacker payoff = D_j - c_j.
           --payoff dice (default) uses the segmentation loss for D_j; resid and
           tau use downstream damage after cut-and-stitch (fcsr/payoff.py).

Followers (re-solved every --lp-every leader steps, not once per epoch):
  lp      pessimistic near-best response
              max_y y.D  s.t. y in simplex, y.A >= max_k A_k - eps_A
          (note.txt wrote min_y y.D: that is the optimistic follower)
  lp + --cesaro   play the running average of LP responses (fictitious-play
          smoothing; removes the epoch-to-epoch flip-flop that caused stale drift)
  hedge   multiplicative weights on cumulative A (no-regret; average play
          converges to equilibrium in the zero-sum restriction)
  kl_dro  y ∝ exp(A / tau): KL-DRO baseline (the note's DRO comparison)

Diagnostics per solve: value y.D, exploitability max_j D_j - y.D, entropy,
stale drift |y_prev.D - y.D|, Cesàro-averaged payoffs (mfg.py CesaroTracker idea).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
from scipy.optimize import linprog

from .artifacts import P_DIM, Template, make_batch, template_from_point
from .model import bce_dice_loss
from .payoff import payoff as downstream_payoff
from .payoff import sample_raw
from .qpso import make_qpso


def pessimistic_lp(D: np.ndarray, A: np.ndarray, eps_A: float):
    M = len(D)
    res = linprog(c=-D, A_ub=-A[None], b_ub=[-(A.max() - eps_A)],
                  A_eq=np.ones((1, M)), b_eq=[1.0], bounds=[(0, None)] * M, method="highs")
    if not res.success:                          # attacker's pure best response
        y = np.zeros(M); y[int(np.argmax(A))] = 1.0
        return y
    y = np.clip(res.x, 0, None)
    return y / y.sum()


def _pad(v, M):
    return np.concatenate([v, np.zeros(M - len(v))]) if len(v) < M else v


def tau_schedule(kind, tau, tau_lo=None, tau_hi=None, period=10, total=200):
    """Best-response temperature per follower solve k.
    const: tau. otto: alternate tau_lo / tau_hi every `period` solves (strokes on
    either side of the exceptional point). anneal: log-linear tau_hi -> tau_lo."""
    if kind == "const":
        return lambda k: tau
    if kind == "otto":
        return lambda k: tau_lo if (k // period) % 2 == 0 else tau_hi
    if kind == "anneal":
        return lambda k: float(np.exp(np.log(tau_hi) + (np.log(tau_lo) - np.log(tau_hi)) * min(k / total, 1.0)))
    raise ValueError(kind)


class Follower:
    def __init__(self, kind="lp", eps_A=0.02, cesaro=True, hedge_eta=2.0, dro_tau=0.1,
                 floor=0.0, tau_fn=None, mfg_kappa=0.5, mfg_rho=0.5, mfg_dt=1.0):
        assert kind in ("lp", "hedge", "kl_dro", "mfg")
        self.kind, self.eps_A, self.cesaro = kind, eps_A, cesaro
        self.tau_fn = tau_fn or (lambda k: 0.1)
        self.mfg_kappa, self.mfg_rho, self.mfg_dt = mfg_kappa, mfg_rho, mfg_dt
        self.m = None
        self.tau_now = None
        self.eta, self.tau, self.floor = hedge_eta, dro_tau, floor
        self.k = 0
        self.y_avg = None
        self.S = None                            # cumulative payoffs (hedge)
        self.y_play = None
        self.cum_value = 0.0

    def update(self, D: np.ndarray, A: np.ndarray, feasible=None):
        """feasible: bool mask; infeasible templates (e.g. visibility below the
        floor) are removed from the attacker's action set (y_j = 0)."""
        M = len(D)
        self.k += 1
        F = np.ones(M, bool) if feasible is None else np.asarray(feasible, bool)
        A = np.where(F, A, -1e9)
        if self.kind == "lp":
            y = np.zeros(M)
            y[F] = pessimistic_lp(D[F], A[F], self.eps_A)
            if self.cesaro:
                self.y_avg = y if self.y_avg is None else \
                    _pad(self.y_avg, M) + (y - _pad(self.y_avg, M)) / self.k
                y = self.y_avg
        elif self.kind == "mfg":
            # Mean-field attacker population: Pontryagin best response (logit rates,
            # temperature tau), stationary HJB value for the current payoff,
            # Kolmogorov transport over one solve interval (exact via expm).
            from scipy.linalg import expm
            from epgame.mfg import MFGParams, optimal_rates, stationary_value
            tau = float(self.tau_fn(self.k - 1)); self.tau_now = tau
            idx = np.where(F)[0]
            P = MFGParams(v0=np.zeros(len(idx)), c=np.zeros(len(idx)), vmin=np.zeros(len(idx)),
                          kappa=self.mfg_kappa, tau=tau, rho=self.mfg_rho)
            u = stationary_value(A[idx], P)
            Q = optimal_rates(u, P); Q = Q - np.diag(Q.sum(1))
            m = np.ones(M) / M if self.m is None else _pad(self.m, M)
            mF = m[idx]; mF = mF / mF.sum() if mF.sum() > 0 else np.ones(len(idx)) / len(idx)
            mF = expm(Q.T * self.mfg_dt) @ mF
            mF = np.clip(mF, 0, None); mF /= mF.sum()
            self.m = np.zeros(M); self.m[idx] = mF
            y = self.m.copy()
        elif self.kind == "hedge":
            self.S = A.copy() if self.S is None else _pad(self.S, M) + A
            z = self.eta * (self.S - self.S.max())
            y = np.exp(z); y /= y.sum()
        else:
            z = (A - A.max()) / self.tau
            y = np.exp(z); y /= y.sum()
        y = np.where(F, y, 0.0); y = y / y.sum()
        if self.floor > 0:
            nf = F.sum()
            y = np.where(F, (1 - self.floor * nf) * y + self.floor, 0.0)
        diag = dict(value=float(y @ D), exploitability=float(D[F].max() - y @ D),
                    n_feasible=int(F.sum()),
                    entropy=float(-(y[y > 0] * np.log(y[y > 0])).sum()),
                    best_response=int(np.argmax(np.where(F, A, -np.inf))))
        if self.y_play is not None:
            diag["drift"] = float(abs(_pad(self.y_play, M) @ D - y @ D))
        if self.tau_now is not None:
            diag["tau"] = self.tau_now
        self.cum_value += diag["value"]
        diag["cesaro_value"] = self.cum_value / self.k
        self.y_play = y
        return y, diag


class ProbeSet:
    """Frozen per-template probe batches + visibility (common random numbers)."""

    def __init__(self, bank, n, crop, label, device, seed=5000, kind="dice"):
        self.bank, self.n, self.crop, self.label, self.device, self.seed = \
            bank, n, crop, label, device, seed
        self.kind = kind
        self.items, self.vis = [], []

    def add(self, t: Template):
        rng = np.random.default_rng(self.seed + 1000 * len(self.items))
        if self.kind != "dice":
            it = sample_raw(self.bank, t, rng, self.n, self.crop, self.label, self.kind)
            it["x_t"] = torch.from_numpy(it["x"]).to(self.device)
            self.items.append(it)
            self.vis.append(it["vis"])
            return
        x, y, _, v = make_batch(self.bank, [t], [1.0], "train", rng, self.n, self.crop,
                                self.label, return_vis=True)
        self.items.append((torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)))
        self.vis.append(float(v.mean()))


@torch.no_grad()
def loss_vector(model, probe: ProbeSet, bs: int = 16) -> np.ndarray:
    was = model.training
    model.eval()
    if probe.kind != "dice":
        out = [downstream_payoff(model, it, probe.kind, probe.device, bs=bs) for it in probe.items]
        model.train(was)
        return np.array(out)
    out = []
    for x, y in probe.items:
        out.append(float(bce_dice_loss(torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)]), y)))
    model.train(was)
    return np.array(out)


def plausibility(templates: Sequence[Template], vis: Sequence[float], w_vis: float,
                 struct_scale: float = 1.0):
    """c_j = struct_scale * hand-set structural cost + w_vis * (1 - visible fraction)."""
    return np.array([struct_scale * t.cost + w_vis * (1.0 - v) for t, v in zip(templates, vis)])


class QPSOOracle:
    """Gradient-free best-response search over the continuous artifact space
    (user's Laughlin-QPSO, fcsr/qpso.py, unchanged). Payoff of a point p:
    D(p) - c_struct(p) - w_vis (1 - vis(p)) on a fixed probe draw."""

    def __init__(self, bank, label, device, w_vis, n_probe=12, crop=4096, particles=10,
                 iters=6, variant="laughlin_qpso", seed=0, struct_scale=1.0, vis_min=0.0,
                 kind="dice"):
        self.bank, self.label, self.device, self.w_vis = bank, label, device, w_vis
        self.kind = kind
        self.norm = 1.0          # downstream payoffs are divided by the catalogue's current max damage
        self.struct_scale = struct_scale
        self.vis_min = vis_min
        self.n_probe, self.crop, self.seed = n_probe, crop, seed
        self.opt = make_qpso(variant, P_DIM, particles=particles, iters=iters,
                             success_threshold=np.inf, seed=seed)

    @torch.no_grad()
    def payoff_of(self, model, t: Template, seed: int) -> float:
        was = model.training
        model.eval()
        rng = np.random.default_rng(seed)
        if self.kind != "dice":
            it = sample_raw(self.bank, t, rng, self.n_probe, self.crop, self.label, self.kind)
            d = downstream_payoff(model, it, self.kind, self.device) / self.norm
            vis = it["vis"]
        else:
            x, y, _, v = make_batch(self.bank, [t], [1.0], "train", rng, self.n_probe, self.crop,
                                    self.label, return_vis=True)
            d = float(bce_dice_loss(model(torch.from_numpy(x).to(self.device)),
                                    torch.from_numpy(y).to(self.device)))
            vis = float(v.mean())
        model.train(was)
        pen = 10.0 if vis < self.vis_min else 0.0          # hard visibility floor
        return d - self.struct_scale * t.cost - self.w_vis * (1.0 - vis) - pen

    def search(self, model, round_id: int):
        f = lambda P: np.array([[self.payoff_of(model, template_from_point(p), self.seed + 7)
                                 for p in P[0]]], np.float32)
        gbest, gval, info = self.opt.optimize_batch(f, bound=1.0, batch=1)
        # winner's-curse correction: re-score on an independent draw
        t = template_from_point(gbest[0], name=f"oracle_r{round_id}")
        fresh = self.payoff_of(model, t, self.seed + 10_000 + round_id)
        return gbest[0], t, float(gval[0]), fresh, info["queries"]


def empirical_spectrum(Y, Dm, k=6, dt=1.0):
    """EP diagnostics of the real training loop: DMD on the logged follower
    strategy y and probe losses D (one row per solve), reduced to k PCA
    components. Returns continuous-time eigenvalues (per solve), the number of
    complex ones and the max Petermann factor."""
    from epgame.spectral import dmd_jacobian, spectrum
    Z = np.concatenate([np.asarray(Y), np.asarray(Dm)], 1)
    Z = Z - Z.mean(0)
    sd = Z.std(0); Z = Z[:, sd > 1e-9] / sd[sd > 1e-9]
    if Z.shape[0] < 3 * k or Z.shape[1] < 2:
        return None
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(k, Vt.shape[0])
    Zr = Z @ Vt[:k].T
    lam, A = dmd_jacobian(Zr, dt, z_star=np.zeros(k), ridge=1e-6)
    _, K = spectrum(A)
    lam = lam[np.argsort(-lam.real)]
    return dict(eig=[[float(x.real), float(x.imag)] for x in lam],
                n_complex=int(np.sum(np.abs(lam.imag) > 1e-6)), petermann_max=float(K.max()))
