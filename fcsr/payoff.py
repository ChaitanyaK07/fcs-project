"""Downstream attacker payoffs (tier 10).

Tiers 1-9 scored the attacker by the defender's segmentation loss (BCE + pooled
Dice). Real-data v2 and tier 9 showed the quantity that matters downstream is
how much artifact signal survives cut-and-stitch, not Dice. These payoffs score
a template by that damage instead:

  resid  residual artifact variance share after cut-and-stitch,
             rho = Var_kept(art) / Var_kept(x),  kept = bins with p < thr.
         The stitched trace's correlation is contaminated in proportion to
         rho. Cheap and low-noise; in [0, 1], same scale as the Dice loss.
  tau    |log(tau_D(corrected) / tau_D(molecules only))|, clipped at TAU_CLIP,
         one-species 2D fit (fcsr.metrics.fit_taud) on full-length traces of
         molecule groups with tau_D >= 3 ms (the only ones resolvable at 1 ms
         bins). The literal downstream metric, but slower and noisier.

Both use thresholded predictions (thr 0.5, as at deployment).
"""
from __future__ import annotations

import numpy as np
import torch

from .artifacts import robust_scale, sample_artifact
from .metrics import cut_and_stitch, fit_taud
from .sim import tau_d_ms

PAYOFFS = ("dice", "resid", "tau")
TAU_CLIP = 2.0
TAUD_MIN_MS = 3.0


def resolvable_groups(bank, taud_min_ms=TAUD_MIN_MS):
    g = [i for i, D in enumerate(bank.D_mol) if tau_d_ms(float(D)) >= taud_min_ms]
    if not g:
        raise ValueError("no molecule group with tau_D >= %.1f ms in this bank" % taud_min_ms)
    return g


def sample_raw(bank, tpl, rng, n, crop, label, kind):
    """n probe traces for a downstream payoff. Returns dict with the model input
    x (n,1,L) and y, plus raw counts, artifact contribution and molecule trace."""
    groups = resolvable_groups(bank) if kind == "tau" else None
    X, Y, R, A, M, V = [], [], [], [], [], []
    for i in range(n):
        g = groups[i % len(groups)] if groups else None
        x, m, mol, info = sample_artifact(bank, tpl, "train", rng, mol_group=g, label=label,
                                          return_art=True)
        art = info["art"]
        if kind == "resid" and crop is not None and crop < len(x):
            s = int(rng.integers(0, len(x) - crop + 1))
            x, m, art, mol = x[s:s + crop], m[s:s + crop], art[s:s + crop], mol[s:s + crop]
        X.append(robust_scale(x)); Y.append(m); R.append(x); A.append(art); M.append(mol)
        V.append(info["vis_frac"])
    return dict(x=np.stack(X)[:, None], y=np.stack(Y)[:, None], raw=np.stack(R),
                art=np.stack(A), mol=np.stack(M), vis=float(np.mean(V)))


def _resid(raw, art, keep):
    if keep.sum() < 512:
        return 0.0
    vx = float(np.var(raw[keep]))
    return float(np.var(art[keep]) / vx) if vx > 0 else 0.0


def _tau(raw, t_clean, keep):
    if not np.isfinite(t_clean):
        return np.nan
    t_corr = fit_taud(cut_and_stitch(raw, (~keep).astype(float)))
    if not np.isfinite(t_corr) or t_corr <= 0:
        return TAU_CLIP
    return float(min(abs(np.log(t_corr / t_clean)), TAU_CLIP))


@torch.no_grad()
def payoff(model, item, kind, device, thr=0.5, bs=8):
    """Mean downstream damage of one template's probe traces under `model`."""
    x = item["x_t"] if "x_t" in item else torch.from_numpy(item["x"]).to(device)
    prob = torch.cat([torch.sigmoid(model(x[i:i + bs])) for i in range(0, len(x), bs)])
    prob = prob.float().cpu().numpy()[:, 0]
    if kind == "tau" and "t_clean" not in item:          # model-independent: fit once
        item["t_clean"] = [fit_taud(m) for m in item["mol"]]
    vals = []
    for i, (p, r, a) in enumerate(zip(prob, item["raw"], item["art"])):
        keep = p < thr
        vals.append(_resid(r, a, keep) if kind == "resid" else _tau(r, item["t_clean"][i], keep))
    v = np.array(vals, float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
