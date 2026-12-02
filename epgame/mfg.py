"""
Finite-state attacker-defender mean-field game, application-agnostic.

Attacker population m in the simplex over M strategies (artifact templates in
the FCS application). Defender state v_j = vulnerability of strategy j (the
defender's loss on it). Payoff to an attacker at j: r_j(v) = v_j - c_j.

Pontryagin control Hamiltonian (a representative attacker at state j chooses
switching rates alpha_jk >= 0, KL cost relative to a reference rate kappa):

    H^P_j(alpha, p) = r_j + sum_k alpha_jk (p_k - p_j)
                      - tau * sum_k [alpha_jk log(alpha_jk/kappa) - alpha_jk + kappa]

Maximum principle -> pointwise optimal control (a logit best response with
temperature tau):
    alpha*_jk = kappa * exp((p_k - p_j) / tau)
and the maximised Hamiltonian
    H_j(p) = r_j + tau*kappa * sum_{k!=j} (exp((p_k - p_j)/tau) - 1).

Hamilton-Jacobi-Bellman (costate p = value u), discount rho:
    -du_j/dt = H_j(u) - rho u_j          (finite horizon, u(T) = 0)
     rho u_j = H_j(u)                    (stationary)
Kolmogorov forward equation for the population:
    dm/dt = Q(u)^T m,   Q_jk = alpha*_jk (k != j)
Defender mean-field response (patching what the attacker plays, forgetting
otherwise):
    dv_j/dt = -eta m_j (v_j - vmin_j) + phi (v0_j - v_j)

Two solution modes:
  * closed loop   : attacker uses the stationary HJB value for the current v
                    (receding horizon) -> autonomous ODE in (m, v); its
                    Jacobian is what the learning loop's stability depends on.
  * forward-backward sweep (Pontryagin + HJB + Kolmogorov, finite horizon),
    verified by (i) HJB residual, (ii) pointwise maximality of alpha* in H^P,
    (iii) Monte-Carlo of one agent using alpha* reproducing u_j(0).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class MFGParams:
    v0: np.ndarray                  # untrained vulnerability per strategy
    c: np.ndarray                   # plausibility cost per strategy
    vmin: np.ndarray                # vulnerability floor reachable by training
    kappa: float = 1.0              # reference switching rate
    tau: float = 0.1                # best-response temperature
    rho: float = 0.5                # attacker discount
    eta: float = 2.0                # defender patch rate
    phi: float = 0.2                # defender forgetting rate

    @property
    def M(self):
        return len(self.v0)

    def with_(self, **kw):
        return replace(self, **kw)


# ── Pontryagin pieces ─────────────────────────────────────────────────────

def optimal_rates(u, P: MFGParams):
    d = (u[None, :] - u[:, None]) / P.tau
    a = P.kappa * np.exp(np.clip(d, -50, 50))
    np.fill_diagonal(a, 0.0)
    return a


def control_hamiltonian(j, alpha_row, p, r, P: MFGParams):
    """H^P_j for a candidate control row alpha_j. (row entry j ignored)"""
    mask = np.arange(P.M) != j
    a = alpha_row[mask]
    ent = np.where(a > 0, a * np.log(np.maximum(a, 1e-300) / P.kappa), 0.0) - a + P.kappa
    return r[j] + np.sum(a * (p[mask] - p[j])) - P.tau * np.sum(ent)


def hamiltonian(u, r, P: MFGParams):
    d = (u[None, :] - u[:, None]) / P.tau
    e = np.exp(np.clip(d, -50, 50)) - 1.0
    np.fill_diagonal(e, 0.0)
    return r + P.tau * P.kappa * e.sum(1)


def stationary_value(r, P: MFGParams, u0=None, tol=1e-12, it=100):
    """Newton solve of rho u = H(u) (stationary HJB)."""
    u = r / P.rho if u0 is None else u0.copy()
    for _ in range(it):
        a = optimal_rates(u, P)
        F = P.rho * u - hamiltonian(u, r, P)
        if np.max(np.abs(F)) < tol:
            break
        Jm = -a.copy()
        np.fill_diagonal(Jm, P.rho + a.sum(1))
        step = np.linalg.solve(Jm, F)
        lam = 1.0                                   # backtracking keeps Newton stable at small tau
        F0 = np.max(np.abs(F))
        while lam > 1e-4:
            un = u - lam * step
            if np.all(np.isfinite(un)) and np.max(np.abs(P.rho * un - hamiltonian(un, r, P))) < F0:
                break
            lam *= 0.5
        u = un
    return u


# ── closed-loop dynamics ──────────────────────────────────────────────────

def payoff(v, P):
    return v - P.c


def closed_loop_rhs(m, v, P: MFGParams, u_guess=None):
    u = stationary_value(payoff(v, P), P, u_guess)
    a = optimal_rates(u, P)
    Q = a - np.diag(a.sum(1))
    dm = Q.T @ m
    dv = -P.eta * m * (v - P.vmin) + P.phi * (P.v0 - v)
    return dm, dv, u


def pack(m, v):
    return np.concatenate([m[:-1], v])


def unpack(z, M):
    m = np.concatenate([z[:M - 1], [1.0 - z[:M - 1].sum()]])
    return m, z[M - 1:]


_UCACHE = {}


def rhs_z(z, P):
    """Closed-loop vector field in reduced coordinates. The stationary HJB is
    warm-started from the last solution for the same game (big speed-up)."""
    m, v = unpack(z, P.M)
    key = (id(P.v0), P.M)
    dm, dv, u = closed_loop_rhs(m, v, P, _UCACHE.get(key))
    if np.all(np.isfinite(u)):
        _UCACHE[key] = u
    return np.concatenate([dm[:-1], dv])


def simulate(P: MFGParams, T=60.0, dt=0.01, m0=None, v0=None, tau_fn=None, record_every=10,
             max_step=None, method="RK45"):
    """Adaptive RK45 on the closed loop, output on a grid of spacing dt*record_every.
    tau_fn(t) -> tau gives time-dependent best-response temperature (schedules)."""
    from scipy.integrate import solve_ivp
    M = P.M
    m = np.ones(M) / M if m0 is None else m0.copy()
    v = P.v0.copy() if v0 is None else v0.copy()
    f = (lambda t, z: rhs_z(z, P)) if tau_fn is None else (lambda t, z: rhs_z(z, P.with_(tau=tau_fn(t))))
    n_out = int(np.floor(T / (dt * record_every) + 1e-9))
    t_eval = np.minimum(np.arange(n_out + 1) * dt * record_every, T)
    sol = solve_ivp(f, (0.0, T), pack(m, v), t_eval=t_eval, rtol=1e-7, atol=1e-10,
                    max_step=max_step or np.inf, method=method)
    return sol.t, sol.y.T


def equilibrium(P: MFGParams, z0=None, tol=1e-12):
    """Stationary point of the closed loop: relax by simulation, polish by Newton."""
    from scipy.optimize import fsolve
    if z0 is None:
        # LSODA switches to an implicit method when the logit rates make the
        # closed loop stiff (small tau): RK45 crawls there (>10 min per point).
        _, Z = simulate(P, T=80.0, dt=0.02, record_every=4000, method="LSODA")
        z0 = Z[-1]
    z, info, ier, _ = fsolve(lambda z: rhs_z(z, P), z0, full_output=True, xtol=tol)
    return z, float(np.max(np.abs(rhs_z(z, P))))


# ── finite-horizon Pontryagin / HJB / Kolmogorov sweep ────────────────────

def fb_sweep(P: MFGParams, T=20.0, dt=0.01, m0=None, v0=None, omega=0.5, tol=1e-9, max_it=500):
    """Forward-backward fixed point: given (m, v)(t), solve HJB backward for u(t);
    given u(t), transport m forward (Kolmogorov) and evolve v. Damped (fictitious
    play) update of the population path. Returns dict with paths + diagnostics."""
    M, N = P.M, int(round(T / dt))
    m_path = np.tile((np.ones(M) / M if m0 is None else m0), (N + 1, 1))
    v_init = P.v0.copy() if v0 is None else v0.copy()
    hist = []
    for it in range(max_it):
        # forward v given m
        v_path = np.empty((N + 1, M)); v_path[0] = v_init
        for i in range(N):
            v = v_path[i]
            v_path[i + 1] = v + dt * (-P.eta * m_path[i] * (v - P.vmin) + P.phi * (P.v0 - v))
        # backward HJB
        u_path = np.empty((N + 1, M)); u_path[N] = 0.0
        for i in range(N, 0, -1):
            u = u_path[i]
            u_path[i - 1] = u + dt * (hamiltonian(u, payoff(v_path[i], P), P) - P.rho * u)
        # forward Kolmogorov
        m_new = np.empty_like(m_path); m_new[0] = m_path[0]
        for i in range(N):
            a = optimal_rates(u_path[i], P)
            Q = a - np.diag(a.sum(1))
            m_new[i + 1] = m_new[i] + dt * (Q.T @ m_new[i])
        err = float(np.max(np.abs(m_new - m_path)))
        hist.append(err)
        m_path = (1 - omega) * m_path + omega * m_new
        if err < tol:
            break
    # HJB residual (central differences on interior)
    du = (u_path[2:] - u_path[:-2]) / (2 * dt)
    Hs = np.array([hamiltonian(u_path[i], payoff(v_path[i], P), P) - P.rho * u_path[i]
                   for i in range(1, N)])
    hjb_res = float(np.max(np.abs(-du - Hs)))
    return dict(t=np.arange(N + 1) * dt, m=m_path, v=v_path, u=u_path, iters=it + 1,
                fp_err=hist, hjb_residual=hjb_res)


def check_pontryagin_maximality(u, v, P: MFGParams, n_trials=2000, seed=0):
    """alpha* must maximise H^P_j(., u) pointwise: test against random controls."""
    rng = np.random.default_rng(seed)
    r = payoff(v, P)
    a = optimal_rates(u, P)
    worst = -np.inf
    for j in range(P.M):
        h_star = control_hamiltonian(j, a[j], u, r, P)
        assert abs(h_star - hamiltonian(u, r, P)[j]) < 1e-9 * max(1, abs(h_star))
        for _ in range(n_trials // P.M):
            alt = a[j] * np.exp(rng.normal(0, 0.5, P.M))
            worst = max(worst, control_hamiltonian(j, alt, u, r, P) - h_star)
    return worst                     # must be <= 0


def mc_agent_value(sol, P: MFGParams, j0=0, n=4000, seed=0):
    """One representative agent follows alpha*(t) in the converged environment;
    its discounted payoff net of the KL control cost must reproduce u_{j0}(0)
    (Pontryagin == HJB check)."""
    rng = np.random.default_rng(seed)
    t, u, v = sol["t"], sol["u"], sol["v"]
    dt = t[1] - t[0]
    tot = np.zeros(n)
    state = np.full(n, j0)
    for i in range(len(t) - 1):
        r = payoff(v[i], P)
        a = optimal_rates(u[i], P)
        # running reward minus the KL control cost the agent pays (part of H^P)
        kl = np.where(a > 0, a * np.log(np.maximum(a, 1e-300) / P.kappa), 0.0) - a + P.kappa
        np.fill_diagonal(kl, 0.0)
        tot += np.exp(-P.rho * t[i]) * (r[state] - P.tau * kl.sum(1)[state]) * dt
        out = a[state]                                    # (n, M) jump rates
        lam = out.sum(1)
        jump = rng.random(n) < 1 - np.exp(-lam * dt)
        if jump.any():
            p = out[jump] / lam[jump, None]
            c = p.cumsum(1)
            state[jump] = (rng.random(jump.sum())[:, None] > c).sum(1)
    return float(tot.mean()), float(tot.std() / np.sqrt(n))
