"""Segmentation metrics and the downstream FCS metric (tau_D after cut-and-stitch)."""
from __future__ import annotations

import warnings

import multipletau
import numpy as np
from scipy.optimize import curve_fit


def seg_metrics(prob: np.ndarray, y: np.ndarray, thr: float = 0.5):
    """prob, y: (N, L). Per-trace Dice (empty/empty = 1) and pooled prec/sens at thr."""
    p = prob >= thr
    t = y > 0.5
    inter = (p & t).sum(1); ps = p.sum(1); ts = t.sum(1)
    dice = np.where(ps + ts == 0, 1.0, 2 * inter / np.maximum(ps + ts, 1))
    tp, fp, fn = inter.sum(), (p & ~t).sum(), (~p & t).sum()
    return dict(dice=float(dice.mean()), dice_per_trace=dice,
                prec=float(tp / max(tp + fp, 1)), sens=float(tp / max(tp + fn, 1)))


def _g2d(tau, n, taud, ginf):
    return ginf + (1.0 / n) / (1.0 + tau / taud)


def fit_taud(trace: np.ndarray, dt_ms: float = 1.0, max_lag_frac: float = 0.1):
    """Multi-tau ACF + one-species 2D diffusion fit. Returns tau_D in ms (nan on failure)."""
    trace = np.asarray(trace, np.float64)
    if len(trace) < 512 or trace.mean() <= 0:
        return np.nan
    g = multipletau.autocorrelate(trace, m=16, normalize=True, deltat=dt_ms)
    g = g[1:]                                   # drop lag 0 (shot-noise spike)
    g = g[g[:, 0] <= max_lag_frac * len(trace) * dt_ms]
    tau, y = g[:, 0], g[:, 1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p0 = (1.0 / max(y[0], 1e-6), 10.0, 0.0)
            popt, _ = curve_fit(_g2d, tau, y, p0=p0, bounds=([1e-3, 0.05, -1], [1e6, 1e4, 1]),
                                maxfev=5000)
        return float(popt[1])
    except Exception:
        return np.nan


def cut_and_stitch(raw: np.ndarray, mask: np.ndarray, min_len: int = 512):
    """Seltmann's cut-and-stitch: drop flagged points and concatenate the rest."""
    keep = raw[mask < 0.5]
    return keep if len(keep) >= min_len else np.array([])


def downstream_errors(raw, mol, prob, D_mol, thr=0.5, taud_min_ms=3.0):
    """Relative tau_D error of the corrected trace vs the same trace without clusters.

    Only molecule groups with tau_D >= taud_min_ms are scored: at 1 ms binning the
    0.23 ms and 1.13 ms groups are not resolvable by any method.
    """
    from .sim import tau_d_ms
    out = []
    for r, m, p, D in zip(raw, mol, prob, D_mol):
        if tau_d_ms(D) < taud_min_ms:
            continue
        t_clean = fit_taud(m)
        t_corr = fit_taud(cut_and_stitch(r, (p >= thr).astype(float)))
        t_unc = fit_taud(r)
        out.append((D, t_clean, t_corr, t_unc))
    a = np.array(out, float)
    rel_corr = np.abs(a[:, 2] - a[:, 1]) / a[:, 1]
    rel_unc = np.abs(a[:, 3] - a[:, 1]) / a[:, 1]
    return dict(rel_err_corr=rel_corr, rel_err_uncorr=rel_unc, rows=a)
