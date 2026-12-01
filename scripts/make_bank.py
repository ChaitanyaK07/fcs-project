"""Simulate the molecule and cluster trace banks with a sample-level split.

Usage: python scripts/make_bank.py OUT_DIR [--mol-per-group 36] [--workers 2]
Writes OUT_DIR/bank.npz.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fcsr.sim import (CLUSTER_GROUPS, D_MOL, HELDOUT_CLUSTER_GROUPS,  # noqa: E402
                      simulate_cluster_trace, simulate_molecule_trace)


def _mol_job(args):
    gi, k, seed = args
    rng = np.random.default_rng(seed)
    x, n = simulate_molecule_trace(D_MOL[gi], rng)
    return gi, k, x, n


def split_idx(n, fr=(0.67, 0.11, 0.22)):
    a = int(round(n * fr[0])); b = int(round(n * fr[1]))
    return {"train": np.arange(0, a), "val": np.arange(a, a + b), "test": np.arange(a + b, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mol-per-group", type=int, default=36)
    ap.add_argument("--clu-per-group", type=int, default=120)
    ap.add_argument("--heldout-per-group", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ss = np.random.SeedSequence(a.seed)
    jobs = []
    child = ss.spawn(len(D_MOL) * a.mol_per_group + 1)
    for gi in range(len(D_MOL)):
        for k in range(a.mol_per_group):
            jobs.append((gi, k, child[gi * a.mol_per_group + k]))
    t0 = time.time()
    mol = np.zeros((len(D_MOL), a.mol_per_group, 16384), np.float32)
    nmol = np.zeros((len(D_MOL), a.mol_per_group), np.int32)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (gi, k, x, n) in enumerate(ex.map(_mol_job, jobs, chunksize=4)):
            mol[gi, k] = x; nmol[gi, k] = n
            if i % 40 == 0:
                print(f"mol {i}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    rng = np.random.default_rng(child[-1])
    out = {"mol": mol, "nmol": nmol, "D_mol": np.array(D_MOL)}
    for g in CLUSTER_GROUPS:
        out[f"clu_{g}"] = np.stack([simulate_cluster_trace(g, rng) for _ in range(a.clu_per_group)])
    for g in HELDOUT_CLUSTER_GROUPS:
        out[f"clu_{g}"] = np.stack([simulate_cluster_trace(g, rng) for _ in range(a.heldout_per_group)])
    for name, n in (("mol", a.mol_per_group), ("clu", a.clu_per_group)):
        for sp, idx in split_idx(n).items():
            out[f"split_{name}_{sp}"] = idx
    np.savez_compressed(os.path.join(a.out, "bank.npz"), **out)
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
