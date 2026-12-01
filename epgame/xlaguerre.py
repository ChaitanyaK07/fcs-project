"""
Exceptional (X1) Laguerre machinery for a continuous-state MFG on x > 0.

X1-Laguerre polynomials (Gomez-Ullate, Kamran, Milson):
    Lhat_n(x) = -(x+k+1) L^{(k)}_{n-1}(x) + L^{(k)}_{n-2}(x),  n >= 1, k > 0
    T_k[y] = x y'' - ((x-k)/(x+k)) ((x+k+1) y' - y),   T_k[Lhat_n] = -(n-1) Lhat_n
(verified symbolically, n = 1..5). T_k has a zero-order term, so it is not a
Markov generator; the Doob transform with h = Lhat_1 = -(x+k+1) gives one:

    G f = x f'' + bt(x) f',
    bt(x) = [2x(x+k) + (k-x)(x+k+1)^2] / [(x+k)(x+k+1)]
    G phi_n = -(n-1) phi_n,   phi_n = Lhat_n / Lhat_1   (rational functions)
    reversible w.r.t. pi(x) ∝ x^k e^{-x} (x+k+1)^2 / (x+k)^2

(all verified symbolically). So the rational functions phi_n diagonalise the
population generator EXACTLY; a classical-Laguerre Galerkin basis or finite
differences only approximate it (rational drift).

Linearised attacker-defender MFG on x (attacker intensity), temperature tau:
    density   delta m = pi f,        f_t = G f - (1/tau) G du
    HJB       (rho - G) du = w(x) dv          (payoff profile w, defender state dv)
    defender  dv_t = -eta <delta m, w> - phi dv
(the control drift (x/tau) u' gives the flux term; for this reversible G the
operator (1/pi) d/dx (pi x d/dx) equals G). Galerkin in any basis psi:
    B a' = A a - (1/tau) A b,  (rho B - A) b = c dv,  dv' = -eta c.a - phi dv
with B = <psi_i, psi_j>_pi, A = -<x psi_i', psi_j'>_pi, c_i = <w, psi_i>_pi.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import polynomial as npoly
from scipy.special import genlaguerre, roots_genlaguerre


def lag_coeffs(n, k):
    """Power-series coefficients (low->high) of L_n^{(k)}."""
    if n < 0:
        return np.zeros(1)
    return genlaguerre(n, k).coeffs[::-1].astype(float)


def x1_coeffs(n, k):
    a = npoly.polymul([-(k + 1.0), -1.0], lag_coeffs(n - 1, k))
    return npoly.polyadd(a, lag_coeffs(n - 2, k)) if n >= 2 else a


class Quadrature:
    """Generalised Gauss-Laguerre nodes; integrals against pi(x) dx."""

    def __init__(self, k, n_nodes=200):
        self.k = k
        x, w = roots_genlaguerre(n_nodes, k)            # weight x^k e^{-x}
        ratio = (x + k + 1) ** 2 / (x + k) ** 2
        self.x, self.w = x, w * ratio
        self.w = self.w / self.w.sum()                  # normalised pi

    def ip(self, f, g):
        return float(np.sum(self.w * f * g))


def basis_x1(N, k, x):
    """phi_n = Lhat_n/Lhat_1, n = 1..N, values and derivatives at x."""
    h = npoly.polyval(x, x1_coeffs(1, k)); dh = -np.ones_like(x)
    V, dV = [], []
    for n in range(1, N + 1):
        c = x1_coeffs(n, k)
        p, dp = npoly.polyval(x, c), npoly.polyval(x, npoly.polyder(c))
        V.append(p / h); dV.append((dp * h - p * dh) / h ** 2)
    return np.array(V), np.array(dV)


def basis_laguerre(N, k, x):
    """Classical generalised Laguerre L_n^{(k)}, n = 0..N-1 (scaled for conditioning)."""
    V, dV = [], []
    for n in range(N):
        c = lag_coeffs(n, k)
        s = 1.0 / np.sqrt(max(np.sum(c ** 2), 1e-300))
        V.append(npoly.polyval(x, c) * s); dV.append(npoly.polyval(x, npoly.polyder(c)) * s)
    return np.array(V), np.array(dV)


def galerkin_system(V, dV, q: "Quadrature", w_fn, tau, rho, eta, phi):
    """Linear system matrix for state (a, dv) in basis V (n_basis x n_nodes)."""
    W = q.w
    B = (V * W) @ V.T
    A = -(dV * W * q.x) @ dV.T
    c = (V * W) @ w_fn(q.x)
    Binv = np.linalg.inv(B)
    b_of_dv = np.linalg.solve(rho * B - A, c)            # du coefficients per unit dv
    n = len(V)
    S = np.zeros((n + 1, n + 1))
    S[:n, :n] = Binv @ A
    S[:n, n] = -(1.0 / tau) * (Binv @ (A @ b_of_dv))
    S[n, :n] = -eta * c
    S[n, n] = -phi
    return S, B, A


def fd_system(N, k, w_fn, tau, rho, eta, phi, X=None):
    """Finite-volume discretisation of the same linearised MFG on [0, X], N cells
    (flux form d/dx(pi x d/dx) / pi, no-flux boundaries)."""
    X = X or (40.0 + 4 * k)
    edges = np.linspace(0, X, N + 1); xc = 0.5 * (edges[1:] + edges[:-1]); h = edges[1] - edges[0]
    pi_fn = lambda x: x ** k * np.exp(-x) * (x + k + 1) ** 2 / (x + k) ** 2
    pc = pi_fn(xc); pe = pi_fn(edges[1:-1]) * edges[1:-1]
    pc_mass = pc * h; pc_mass = pc_mass / pc_mass.sum()
    G = np.zeros((N, N))
    for i in range(N):
        if i > 0:
            G[i, i - 1] += pe[i - 1] / (pc[i] * h * h); G[i, i] -= pe[i - 1] / (pc[i] * h * h)
        if i < N - 1:
            G[i, i + 1] += pe[i] / (pc[i] * h * h); G[i, i] -= pe[i] / (pc[i] * h * h)
    wv = w_fn(xc)
    du = np.linalg.solve(rho * np.eye(N) - G, wv)        # per unit dv
    S = np.zeros((N + 1, N + 1))
    S[:N, :N] = G
    S[:N, N] = -(1.0 / tau) * (G @ du)
    S[N, :N] = -eta * pc_mass * wv
    S[N, N] = -phi
    return S, G


# ── closed-form EP condition in the exceptional eigenbasis ───────────────

def secular_coefficients(N, w_fn, q: "Quadrature", rho):
    """In the X1 eigenbasis G is diagonal (mu_n = n-1), so the linearised MFG is
    diagonal + rank one and its eigenvalues solve the secular equation
        F(lam; tau) = lam + phi + (eta/tau) * sum_n s_n / (lam + mu_n) = 0,
        s_n = mu_n c_n^2 / (nu_n (rho + mu_n)) >= 0,
    c_n = <w, phi_n>_pi, nu_n = ||phi_n||_pi^2. Returns (mu, s)."""
    V, _ = basis_x1(N, K_DEFAULT if False else q.k, q.x)
    nu = (V ** 2 * q.w).sum(1)
    c = (V * q.w) @ w_fn(q.x)
    mu = np.arange(N, dtype=float)                       # n-1 for n = 1..N
    s = np.where(mu > 0, mu * c ** 2 / (nu * (rho + mu)), 0.0)
    return mu[1:], s[1:]                                  # mass mode (mu=0) carries no coupling


def secular_eps(mu, s, eta, phi, n_grid=4000):
    """All EPs: double roots F = dF/dlam = 0  <=>  lam + phi + S1/S2 = 0 with
    tau = eta * S2(lam), S_p = sum s_n/(lam+mu_n)^p. Roots are searched on each
    interval between consecutive poles -mu_n and to the right of -mu_min.
    Returns list of (tau_EP, lam_EP), sorted by tau descending (first EP first)."""
    from scipy.optimize import brentq
    poles = np.sort(-mu)
    edges = list(poles) + [poles[-1] + 50.0 * (1 + abs(poles[-1]))]
    out = []

    def h(l):
        d = l + mu
        S1 = np.sum(s / d); S2 = np.sum(s / d ** 2)
        return l + phi + S1 / S2

    def hvec(g):
        d = g[:, None] + mu[None, :]
        return g + phi + (s / d).sum(1) / (s / d ** 2).sum(1)

    for lo, hi in zip(edges[:-1], edges[1:]):
        g = np.linspace(lo, hi, n_grid)[1:-1]
        hv = hvec(g)
        for i in np.where(np.sign(hv[:-1]) * np.sign(hv[1:]) < 0)[0]:
            # skip sign changes across a near-pole blow-up
            if abs(hv[i]) > 1e6 or abs(hv[i + 1]) > 1e6:
                continue
            l = brentq(h, g[i], g[i + 1], xtol=1e-15, rtol=1e-15, maxiter=500)
            tau = eta * np.sum(s / (l + mu) ** 2)
            out.append((float(tau), float(l)))
    return sorted(out, reverse=True)
