"""Aggregate eval_<ckpt>.json over seeds; paired bootstrap CIs between arms.

  CKPT=final ROOT=runs python scripts/compare.py baseline fixed_aug game
Arms are run-directory prefixes: <ROOT>/<arm>_s<seed>/eval_<CKPT>.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fcsr.artifacts import CATALOGUE, HELDOUT, SELTMANN  # noqa: E402

CKPT = os.environ.get("CKPT", "final")
ROOT = os.environ.get("ROOT", "runs")
CAT = [t.name for t in CATALOGUE if t not in SELTMANN]
HO = [t.name for t in HELDOUT]


def load(arm):
    runs = sorted(glob.glob(f"{ROOT}/{arm}_s*/eval_{CKPT}.json"))
    return [json.load(open(r))["results"] for r in runs]


VIS_MIN = float(os.environ.get("VIS_MIN", 0.7))


def detectable(res, names):
    """Sets whose labelled points are mostly visible (vis >= VIS_MIN); older evals
    without a vis field count as detectable."""
    return [n for n in names if n in res and res[n].get("vis", 1.0) >= VIS_MIN]


def summary(res):
    d = {k: v["dice"] for k, v in res.items()}
    cd = detectable(res, CAT)
    out = {"id": d["id"], "cat_mean": np.mean([d[k] for k in CAT]), "cat_worst": min(d[k] for k in CAT),
           "catdet_mean": np.mean([d[k] for k in cd]), "catdet_worst": min(d[k] for k in cd),
           "hodet_mean": np.mean([d[k] for k in detectable(res, HO)]),
           "ho_mean": np.mean([d[k] for k in HO if k in d]), "ho_worst": min(d[k] for k in HO if k in d)}
    for k in ("id", "dim", "ho_c3", "ho_c0003"):
        if "taud_relerr_corr" in res[k]:
            out[f"tauD_{k}"] = float(np.nanmedian(res[k]["taud_relerr_corr"]))
    return out


def boot_ci(diff, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff)
    m = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_trace(runs, names):
    """Seed-averaged per-trace Dice concatenated over the given sets."""
    return np.concatenate([np.mean([r[n]["dice_per_trace"] for r in runs], 0) for n in names])


def main():
    arms = sys.argv[1:]
    data = {a: load(a) for a in arms}
    print(f"checkpoint: {CKPT}")
    keys = None
    for a in arms:
        S = [summary(r) for r in data[a]]
        keys = keys or list(S[0])
        cells = [f"{np.mean([s[k] for s in S]):.3f}±{np.std([s[k] for s in S]):.3f}" for k in keys]
        print(f"{a:14s} n={len(S)}  " + "  ".join(f"{k}={c}" for k, c in zip(keys, cells)))
    print("\nper-set Dice (seed mean):")
    names = [n for n in ["id"] + CAT + HO if all(n in r for r in data[arms[0]])]
    print("set".ljust(22) + "".join(a[:12].rjust(13) for a in arms))
    for n in names:
        print(n.ljust(22) + "".join(f"{np.mean([r[n]['dice'] for r in data[a]]):13.3f}" for a in arms))
    print("\npaired bootstrap (per-trace Dice, seed-averaged), mean diff [95% CI]:")
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            ho = [n for n in HO if n in data[a][0]]
            cdet = detectable(data[a][0], CAT)
            hdet = detectable(data[a][0], HO)
            for label, ns in (("id", ["id"]), ("catalogue", CAT), ("catalogue-detectable", cdet), ("heldout", ho),
                              ("heldout-detectable", hdet)):
                m, lo, hi = boot_ci(per_trace(data[b], ns) - per_trace(data[a], ns))
                print(f"  {b} - {a} [{label}]: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print("\ntau_D relative error after cut-and-stitch (median over traces, pooled seeds):")
    for n in ("id", "dim", "ho_c3", "ho_c0003"):
        row = []
        for a in arms:
            v = np.concatenate([r[n]["taud_relerr_corr"] for r in data[a]])
            row.append(f"{np.nanmedian(v):.3f}")
        unc = np.nanmedian(data[arms[0]][0][n]["taud_relerr_uncorr"])
        print(f"  {n:10s} " + "  ".join(f"{a}={v}" for a, v in zip(arms, row)) + f"  (uncorrected={unc:.3f})")


if __name__ == "__main__":
    main()
