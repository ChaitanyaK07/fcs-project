"""Regression tests for the application-agnostic MFG / exceptional-point core.

    python -m pytest -q tests/test_epgame.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from epgame.mfg import (MFGParams, check_pontryagin_maximality, equilibrium, fb_sweep,  # noqa: E402
                        hamiltonian, mc_agent_value, optimal_rates, rhs_z, stationary_value, unpack)
from epgame.spectral import eps_response, jacobian, locate_ep, loglog_slope, spectrum  # noqa: E402
from epgame.xlaguerre import (Quadrature, basis_x1, galerkin_system, secular_coefficients,  # noqa: E402
                              secular_eps)

G2 = MFGParams(v0=np.array([1.0, 1.0]), c=np.zeros(2), vmin=np.array([0.2, 0.2]),
               kappa=1.0, rho=0.5, eta=2.0, phi=0.2, tau=0.1)


def test_stationary_hjb_residual():
    P = G2.with_(v0=np.array([1.0, 0.7]), tau=0.2)
    r = P.v0 - P.c
    u = stationary_value(r, P)
    assert np.max(np.abs(P.rho * u - hamiltonian(u, r, P))) < 1e-10


def test_g2_ep_matches_closed_form():
    z, _ = equilibrium(G2)
    vs = unpack(z, 2)[1][0]
    a, c = 2 * G2.kappa, G2.eta / 2 + G2.phi
    analytic = 2 * G2.eta * G2.kappa * (vs - G2.vmin[0]) / ((G2.rho + 2 * G2.kappa) * ((a - c) / 2) ** 2)

    def J(t):
        P = G2.with_(tau=t)
        zz, _ = equilibrium(P, z0=z)
        return jacobian(lambda q: rhs_z(q, P), zz)
    assert abs(locate_ep(J, 0.01, 50.0, tol=1e-10) - analytic) < 1e-6 * analytic


def test_sqrt_eps_at_ep():
    z, _ = equilibrium(G2)
    P = G2.with_(tau=4.0 / 3.0)
    J = jacobian(lambda q: rhs_z(q, P), equilibrium(P, z0=z)[0])
    E = np.random.default_rng(1).normal(size=J.shape)
    eg = np.logspace(-9, -5, 9)
    assert abs(loglog_slope(eg, eps_response(J, E, eg)) - 0.5) < 0.1
    _, K = spectrum(J)
    assert K.max() > 1e4


def test_pontryagin_maximality_and_mc_value():
    P = MFGParams(v0=np.array([1.0, 0.8, 0.6]), c=np.array([0.0, 0.05, 0.1]),
                  vmin=np.array([0.2, 0.1, 0.3]), tau=0.3)
    sol = fb_sweep(P, T=6.0, dt=0.005, tol=1e-10)
    i = len(sol["t"]) // 3
    assert check_pontryagin_maximality(sol["u"][i], sol["v"][i], P) <= 1e-9
    mc, se = mc_agent_value(sol, P, j0=0, n=8000, seed=0)
    assert abs(mc - sol["u"][0][0]) < 0.01


def test_x1_generator_exact():
    q = Quadrature(2.0, 200)
    V, dV = basis_x1(8, 2.0, q.x)
    B = (V * q.w) @ V.T; A = -(dV * q.w * q.x) @ dV.T
    ev = np.sort(np.linalg.eigvals(np.linalg.solve(B, A)).real)[::-1]
    assert np.max(np.abs(ev + np.arange(8))) < 1e-10


def test_secular_equals_bisection():
    q = Quadrature(2.0, 200)
    w = lambda x: x / (x + 1.0)
    mu, s = secular_coefficients(12, w, q, 0.5)
    tau_sec = secular_eps(mu, s, 2.0, 0.2)[0][0]
    V, dV = basis_x1(12, 2.0, q.x)
    nc = lambda t: int(np.sum(np.abs(np.linalg.eigvals(galerkin_system(V, dV, q, w, t, 0.5, 2.0, 0.2)[0]).imag) > 1e-9))
    assert nc(tau_sec * 1.001) == 0 and nc(tau_sec * 0.999) > 0
