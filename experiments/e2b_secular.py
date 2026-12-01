"""E2b: closed-form EP condition in the exceptional (X1) eigenbasis vs brute-force search.

  python experiments/e2b_secular.py --out results/e2

For each payoff profile w(x) and basis size N: tau_EP from the secular
double-root condition (lam + phi + S1/S2 = 0, tau = eta*S2) vs tau_EP from
eigenvalue bisection on the Galerkin matrix; timings; and the EP map in
(eta, phi) computed in closed form (impractical by brute force).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from epgame.xlaguerre import Quadrature, secular_coefficients, secular_eps  # noqa: E402
import experiments.e2_xlaguerre as e2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    q = Quadrature(e2.K, 220)
    R = {}
    for prof, w_fn in e2.PROFILES.items():
        rows = []
        for N in (8, 12, 16, 20, 24):
            t = time.time(); mu, s = secular_coefficients(N, w_fn, q, e2.RHO)
            sec = secular_eps(mu, s, e2.ETA, e2.PHI); t_sec = time.time() - t
            t = time.time(); bis = e2.first_ep("x1", N, w_fn, q); t_bis = time.time() - t
            rows.append(dict(N=N, tau_secular=sec[0][0], lam_secular=sec[0][1], n_eps=len(sec),
                             tau_bisection=bis, rel_diff=abs(sec[0][0] - bis) / bis,
                             sec_seconds=t_sec, bisection_seconds=t_bis))
            print(prof, rows[-1], flush=True)
        # closed-form EP map over (eta, phi)
        mu, s = secular_coefficients(20, w_fn, q, e2.RHO)
        etas = np.logspace(-1, 1, 21); phis = np.logspace(-2, 0.5, 21)
        t = time.time()
        grid = [[(secular_eps(mu, s, eta, phi) or [(np.nan, np.nan)])[0][0] for phi in phis] for eta in etas]
        R[prof] = dict(convergence=rows, map_eta=etas.tolist(), map_phi=phis.tolist(),
                       map_tau_ep=grid, map_seconds=time.time() - t)
        print(f"{prof}: EP map 21x21 in {time.time()-t:.1f}s", flush=True)
    json.dump(R, open(os.path.join(a.out, "e2b_secular.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
