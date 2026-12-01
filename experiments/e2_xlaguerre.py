"""E2: exceptional-Laguerre spectral method for a continuous-state attacker-defender MFG.

  python experiments/e2_xlaguerre.py --out results/e2

1. Exactness: Galerkin matrix of the population generator G in the X1-rational
   basis vs classical Laguerre (eigenvalue errors per mode).
2. EP location in the best-response temperature tau for the linearised MFG
   (density + HJB value + defender), as a function of basis size N, for
   X1-rational Galerkin, classical-Laguerre Galerkin, and finite volumes.
   Two payoff profiles w(x), neither in the X1 span.
3. At the located EP: Petermann factor and sqrt(eps) response.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from epgame.spectral import eps_response, loglog_slope, spectrum  # noqa: E402
from epgame.xlaguerre import (Quadrature, basis_laguerre, basis_x1, fd_system,  # noqa: E402
                              galerkin_system)

K = 2.0
RHO, ETA, PHI = 0.5, 2.0, 0.2
PROFILES = {"saturating": lambda x: x / (x + 1.0), "exp": lambda x: 1.0 - np.exp(-x / 2.0)}


def n_complex(S):
    w = np.linalg.eigvals(S)
    return int(np.sum(np.abs(w.imag) > 1e-9 * max(1.0, np.abs(w).max())))


def system(method, N, tau, w_fn, q):
    if method == "x1":
        V, dV = basis_x1(N, K, q.x)
        return galerkin_system(V, dV, q, w_fn, tau, RHO, ETA, PHI)[0]
    if method == "laguerre":
        V, dV = basis_laguerre(N, K, q.x)
        return galerkin_system(V, dV, q, w_fn, tau, RHO, ETA, PHI)[0]
    return fd_system(N, K, w_fn, tau, RHO, ETA, PHI)[0]


def first_ep(method, N, w_fn, q, lo=1e-3, hi=1e3):
    """Largest tau at which a complex pair appears (scanning down from weak coupling)."""
    f = lambda t: n_complex(system(method, N, t, w_fn, q))
    if f(hi) != 0:
        return np.nan
    grid = np.logspace(np.log10(hi), np.log10(lo), 40)
    prev = hi
    for t in grid[1:]:
        if f(t) > 0:
            a, b = t, prev
            for _ in range(80):
                mid = np.sqrt(a * b)
                if f(mid) > 0:
                    a = mid
                else:
                    b = mid
                if b / a - 1 < 1e-13:
                    break
            return float(np.sqrt(a * b))
        prev = t
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    q = Quadrature(K, 220)
    R = {"k": K, "rho": RHO, "eta": ETA, "phi": PHI}

    # 1. exactness of the generator
    ex = {}
    for name, fn in (("x1", basis_x1), ("laguerre", basis_laguerre)):
        for N in (8, 16, 24):
            V, dV = fn(N, K, q.x)
            B = (V * q.w) @ V.T; A = -(dV * q.w * q.x) @ dV.T
            ev = np.sort(np.linalg.eigvals(np.linalg.solve(B, A)).real)[::-1]
            ex[f"{name}_N{N}"] = float(np.max(np.abs(ev - (-np.arange(N)))))
    R["generator_eig_max_error"] = ex
    print("exactness", {k: f"{v:.1e}" for k, v in ex.items()}, flush=True)

    # 2. EP location vs N
    Ns = [3, 4, 5, 6, 8, 10, 12, 16, 20, 24]
    R["ep"] = {}
    for prof, w_fn in PROFILES.items():
        ref_x1 = first_ep("x1", 32, w_fn, Quadrature(K, 300))
        ref_fd = first_ep("fd", 1200, w_fn, q)
        rows = {"x1": [], "laguerre": [], "fd": []}
        for N in Ns:
            for m in ("x1", "laguerre"):
                rows[m].append(first_ep(m, N, w_fn, q))
        for N in (25, 50, 100, 200, 400):
            rows["fd"].append(first_ep("fd", N, w_fn, q))
        R["ep"][prof] = dict(ref_x1_N32=ref_x1, ref_fd_N1200=ref_fd, N_galerkin=Ns,
                             N_fd=[25, 50, 100, 200, 400], tau_ep=rows,
                             rel_err={m: [abs(v - ref_x1) / ref_x1 for v in rows[m]] for m in rows})
        print(f"{prof}: tau_EP ref X1(N=32) {ref_x1:.10f}  FD(N=1200) {ref_fd:.10f}  {time.time()-t0:.0f}s", flush=True)
        for m in rows:
            print(f"   {m:9s}", " ".join(f"{e:.1e}" for e in R["ep"][prof]["rel_err"][m]), flush=True)

        # 3. EP signatures in the exact basis
        S = system("x1", 24, ref_x1, w_fn, q)
        w, Kp = spectrum(S)
        E = np.random.default_rng(0).normal(size=S.shape)
        eg = np.logspace(-10, -5, 11)
        R["ep"][prof]["petermann_at_ep"] = float(Kp.max())
        R["ep"][prof]["sqrt_eps_slope_at_ep"] = loglog_slope(eg, eps_response(S, E, eg))
        R["ep"][prof]["slope_at_2x_tau"] = loglog_slope(eg, eps_response(system("x1", 24, 2 * ref_x1, w_fn, q), E, eg))
        print(f"   Petermann at EP {Kp.max():.2e}; eps-slope at EP {R['ep'][prof]['sqrt_eps_slope_at_ep']:.3f}, "
              f"at 2x tau {R['ep'][prof]['slope_at_2x_tau']:.3f}", flush=True)
    json.dump(R, open(os.path.join(a.out, "e2.json"), "w"), indent=1, default=float)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
