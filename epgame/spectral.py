"""
Exceptional-point tools for game dynamics.

An EP of a parameter-dependent non-Hermitian matrix J(p) is a point where two
eigenvalues AND their eigenvectors coalesce. Diagnostics used here:
  * eigenvalue gap of the closest pair, and the sign change of its
    discriminant (real pair <-> complex-conjugate pair);
  * Petermann factor K_i = |l_i|^2 |r_i|^2 / |l_i^H r_i|^2 (=1 for normal
    matrices, diverges at an EP);
  * sqrt-eps response: |d lambda| ~ eps^(1/2) at a second-order EP, ~ eps away.
Plus DMD estimation of the Jacobian from logged trajectories (for the GPU loop,
where the dynamics are not known in closed form).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eig


def jacobian(f, z, h=1e-6):
    f0 = f(z)
    J = np.empty((len(f0), len(z)))
    for i in range(len(z)):
        e = np.zeros_like(z); e[i] = h
        J[:, i] = (f(z + e) - f(z - e)) / (2 * h)
    return J


def spectrum(J):
    w, vl, vr = eig(J, left=True, right=True)
    K = (np.linalg.norm(vl, axis=0) ** 2 * np.linalg.norm(vr, axis=0) ** 2
         / np.maximum(np.abs(np.sum(vl.conj() * vr, axis=0)) ** 2, 1e-300))
    o = np.argsort(-w.real)
    return w[o], K[o]


def slowest_pair(w):
    """The two eigenvalues with the largest real parts (the modes that set the
    convergence rate) -> (pair, gap)."""
    o = np.argsort(-w.real)
    a, b = w[o[0]], w[o[1]]
    return (a, b), abs(a - b)


def n_complex(w, tol=1e-9):
    return int(np.sum(np.abs(w.imag) > tol))


def locate_ep(J_of_p, p_lo, p_hi, tol=1e-10, it=200):
    """Bisection on the number of complex eigenvalues (changes by 2 at an EP)."""
    f = lambda p: n_complex(np.linalg.eigvals(J_of_p(p)))
    nlo, nhi = f(p_lo), f(p_hi)
    if nlo == nhi:
        return None
    for _ in range(it):
        mid = 0.5 * (p_lo + p_hi)
        if f(mid) == nlo:
            p_lo = mid
        else:
            p_hi = mid
        if p_hi - p_lo < tol * max(1.0, abs(mid)):
            break
    return 0.5 * (p_lo + p_hi)


def eps_response(J, E, eps_grid):
    """max |eigenvalue shift| under J + eps E, for a log-log slope fit."""
    w0 = np.linalg.eigvals(J)
    out = []
    for e in eps_grid:
        w = np.linalg.eigvals(J + e * E)
        # match by nearest neighbour
        out.append(max(min(abs(wi - w0)) for wi in w))
    return np.array(out)


def loglog_slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def dmd_jacobian(Z, dt, z_star=None, ridge=1e-8):
    """Fit z_{t+1} - z* = A (z_t - z*) by ridge least squares and return the
    continuous-time generator log(A)/dt eigenvalues (and A)."""
    Z = np.asarray(Z, float)
    if z_star is None:
        z_star = Z[-max(3, len(Z) // 10):].mean(0)
    X = (Z[:-1] - z_star).T
    Y = (Z[1:] - z_star).T
    A = Y @ X.T @ np.linalg.inv(X @ X.T + ridge * np.eye(X.shape[0]))
    mu = np.linalg.eigvals(A)
    lam = np.log(mu.astype(complex)) / dt
    return lam, A
