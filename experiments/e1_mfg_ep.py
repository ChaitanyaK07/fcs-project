"""E1: exceptional points in a finite-state attacker-defender MFG.

  python experiments/e1_mfg_ep.py --out results/e1          (~10-20 min CPU)

Games
  G2    M=2 symmetric game; EP location known in closed form
  Rk    random M=5 games (k = 0..4)
  FCS   M=12 game calibrated from the FCS tier-1 logs (v0, vmin, c per template;
        eta, phi fitted per follower solve; weakly identified, R^2=0.045)

Measurements
  E1a  Pontryagin/HJB/Kolmogorov consistency (sweep residual, maximality, MC value)
  E1b  spectrum vs best-response temperature tau: EPs, Petermann factor, decay rate,
       oscillation; nonlinear simulation checks the linear predictions
  E1c  sqrt(eps) eigenvalue response at the EP vs linear response away from it
  E1d  attacker leverage: best single-template payoff perturbation's effect on
       the defender's convergence rate, as a function of distance to the EP
  E1e  temperature schedules (fixed tau, tau_EP, Otto cycle across the EP, anneal)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from epgame.mfg import (MFGParams, check_pontryagin_maximality, equilibrium, fb_sweep,  # noqa: E402
                        mc_agent_value, rhs_z, simulate, unpack)
from epgame.spectral import (eps_response, jacobian, locate_ep, loglog_slope,  # noqa: E402
                             n_complex, spectrum)

TIER1 = os.environ.get("TIER1", "/home/claude/tier1/runs_gpu/zenodo/seltmann")


def games(kappa=1.0, n_random=5, phi=0.2, with_fcs=True):
    G = {"G2": MFGParams(v0=np.array([1.0, 1.0]), c=np.zeros(2), vmin=np.array([0.2, 0.2]),
                         kappa=kappa, rho=0.5, eta=2.0, phi=phi)}
    for k in range(n_random):
        r = np.random.default_rng(100 + k)
        v0 = r.uniform(0.5, 1.5, 5)
        G[f"R{k}"] = MFGParams(v0=v0, c=r.uniform(0, 0.1, 5), vmin=v0 * r.uniform(0.1, 0.4, 5),
                               kappa=kappa, rho=0.5, eta=2.0, phi=phi)
    if with_fcs:
        G["FCS"] = fcs_game()
        if G["FCS"] is not None:
            G["FCS"] = G["FCS"].with_(kappa=kappa)
    return G


def fcs_game():
    D, cs = [], None
    for s in range(5):
        p = f"{TIER1}/game_s{s}/solves.jsonl"
        if not os.path.exists(p):
            continue
        S = [json.loads(l) for l in open(p)]
        S = [x for x in S if x["epoch"] >= 4]
        D.append(np.array([x["D"][:12] for x in S])); cs = np.array(S[-1]["c"][:12])
    if not D:
        return None
    D = np.concatenate(D)
    return MFGParams(v0=D.max(0), c=cs, vmin=D.min(0), kappa=1.0, rho=0.5, eta=0.529, phi=0.042)


# ── helpers ───────────────────────────────────────────────────────────────

def J_at(P, z0=None):
    z, res = equilibrium(P, z0=z0)
    return jacobian(lambda q: rhs_z(q, P), z), z, res


def sweep_tau(P, taus):
    out, z = [], None
    for t in taus:
        Pt = P.with_(tau=float(t))
        try:
            J, z_new, res = J_at(Pt, z)
            if not np.all(np.isfinite(J)) or res > 1e-6:
                raise FloatingPointError
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            continue                       # stiff corner of the grid: skip the point
        z = z_new
        w, K = spectrum(J)
        m, v = unpack(z, P.M)
        out.append(dict(tau=float(t), eig_re=w.real.tolist(), eig_im=w.imag.tolist(),
                        abscissa=float(w.real.max()), decay=float(-w.real.max()),
                        osc=float(np.abs(w.imag).max()), n_complex=n_complex(w),
                        slow_complex=bool(abs(w[0].imag) > 1e-9),
                        petermann_max=float(K.max()), eq_residual=res,
                        worst_v=float(v.max()), attacker_value=float(m @ (v - P.c)), z=z.tolist()))
    return out


def find_eps(P, rows):
    """Bisect every change in the number of complex eigenvalues on the tau grid."""
    eps = []
    for a, b in zip(rows[:-1], rows[1:]):
        if a["n_complex"] != b["n_complex"]:
            za = np.array(a["z"])
            f = lambda t: J_at(P.with_(tau=t), za)[0]
            t_ep = locate_ep(f, a["tau"], b["tau"], tol=1e-9)
            if t_ep is not None:
                w, K = spectrum(f(t_ep))
                # dominant iff, just on the complex side, the slowest mode is complex
                wl = np.linalg.eigvals(f(t_ep * (1 - 1e-6)))
                wr = np.linalg.eigvals(f(t_ep * (1 + 1e-6)))
                wc = wl if n_complex(wl) > n_complex(wr) else wr
                top = wc[np.argmax(wc.real)]
                eps.append(dict(tau_ep=t_ep, petermann_at_ep=float(K.max()),
                                dominant=bool(abs(top.imag) > 1e-9),
                                decay_at_ep=float(-w.real.max()),
                                n_complex_left=a["n_complex"], n_complex_right=b["n_complex"]))
    return eps


def dmd_check(P, z_eq, kick=1e-4, n_modes=4):
    """Nonlinear check of the linear spectrum: kick the equilibrium, simulate the
    full nonlinear closed loop, identify eigenvalues by DMD, compare with the
    Jacobian's slowest modes (relative error)."""
    from epgame.spectral import dmd_jacobian
    z_eq = np.array(z_eq)
    Jw = np.linalg.eigvals(jacobian(lambda q: rhs_z(q, P), z_eq))
    Jw = Jw[np.argsort(-Jw.real)]
    rate = -Jw.real.max()
    rng = np.random.default_rng(0)
    m, v = unpack(z_eq, P.M)
    m_k = np.clip(m + kick * rng.normal(size=P.M), 1e-9, None); m_k /= m_k.sum()
    v_k = v + kick * rng.normal(size=P.M)
    T = min(6.0 / max(rate, 1e-3), 300.0)
    dt = T / 600
    ts, Z = simulate(P, T=T, dt=dt, m0=m_k, v0=v_k, record_every=1)
    lam, _ = dmd_jacobian(Z, dt, z_star=z_eq, ridge=1e-14)
    lam = lam[np.argsort(-lam.real)]
    errs = []
    for wj in Jw[:n_modes]:
        errs.append(float(np.min(np.abs(lam - wj)) / max(abs(wj), 1e-9)))
    return dict(jac=[complex(x) for x in Jw[:n_modes]], dmd_err=errs)


def leverage(P, z0, eps=1e-6):
    """Attacker best response: perturb one template's payoff by eps (make it look
    cheaper). Returns (a) the largest change of the defender's convergence rate
    per unit eps and (b) the largest eigenvalue displacement per unit eps
    (diverges ~ eps^-1/2 at an EP)."""
    J0, z, _ = J_at(P, z0)
    w0 = np.linalg.eigvals(J0)
    a0 = w0.real.max()
    best_a, best_d = 0.0, 0.0
    for j in range(P.M):
        c = P.c.copy(); c[j] -= eps
        Jj, _, _ = J_at(P.with_(c=c), z)
        wj = np.linalg.eigvals(Jj)
        best_a = max(best_a, abs(wj.real.max() - a0) / eps)
        best_d = max(best_d, max(np.min(np.abs(x - w0)) for x in wj) / eps)
    return best_a, best_d


def run_schedule(P, tau_fn, T, dt):
    ts, Z = simulate(P, T=T, dt=T / 2000, tau_fn=tau_fn, record_every=1, max_step=dt * 10)
    worst = np.array([unpack(z, P.M)[1].max() for z in Z])
    work = np.array([(lambda m, v: m @ (v - P.c))(*unpack(z, P.M)) for z in Z])
    tail = slice(int(0.8 * len(ts)), None)
    return dict(mean_worst_v=float(np.trapezoid(worst, ts) / ts[-1]), final_worst_v=float(worst[-1]),
                tail_worst_v=float(worst[tail].mean()), tail_osc=float(worst[tail].std()),
                attacker_work=float(np.trapezoid(work, ts) / ts[-1]))


# ── main ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e1")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reuse-phase", action="store_true", help="keep E1a + phase scan from an existing e1.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {}
    t0 = time.time()
    prev = os.path.join(a.out, "e1.json")
    if a.reuse_phase and os.path.exists(prev):
        old = json.load(open(prev))
        R = {k: old[k] for k in ("E1a", "phase") if k in old}

    # E1a ─ consistency
    if "E1a" in R:
        print("reusing E1a and phase scan", flush=True)
    P = MFGParams(v0=np.array([1.0, 0.8, 0.6]), c=np.array([0.0, 0.05, 0.1]),
                  vmin=np.array([0.2, 0.1, 0.3]), kappa=1.0, rho=0.5, eta=2.0, phi=0.2, tau=0.3)
    e1a = R.get("E1a", [])
    for dt in (() if e1a else (0.01, 0.005, 0.0025)):
        sol = fb_sweep(P, T=10.0, dt=dt, omega=0.5, tol=1e-10)
        gaps = [mc_agent_value(sol, P, j0=j, n=20000, seed=j) for j in range(3)]
        e1a.append(dict(dt=dt, sweep_iters=sol["iters"], hjb_residual=sol["hjb_residual"],
                        mc_minus_hjb=[g[0] - sol["u"][0][j] for j, g in enumerate(gaps)],
                        mc_se=[g[1] for g in gaps],
                        maximality_worst_gain=check_pontryagin_maximality(sol["u"][len(sol["t"]) // 3],
                                                                          sol["v"][len(sol["t"]) // 3], P)))
    R["E1a"] = e1a
    print(f"E1a done {time.time()-t0:.0f}s", flush=True)

    # E1-phase ─ where is an EP dominant? (G2 + 3 random games over kappa x phi)
    taus = np.logspace(-2, 2, 20 if a.quick else 32)
    phase = R.get("phase", [])
    for kap in ([] if phase else np.logspace(-1.5, 0.5, 5 if a.quick else 9)):
        for phi in (0.05, 0.2, 0.8):
            for name, G in games(kappa=float(kap), n_random=3, phi=phi, with_fcs=False).items():
                rows = sweep_tau(G, taus)
                eps = find_eps(G, rows)
                phase.append(dict(kappa=float(kap), phi=phi, game=name, n_eps=len(eps),
                                  dominant=any(e["dominant"] for e in eps),
                                  tau_eps=[e["tau_ep"] for e in eps]))
        print(f"phase kappa={kap:.3f} done {time.time()-t0:.0f}s", flush=True)
        json.dump(dict(R, phase=phase), open(os.path.join(a.out, "e1.json"), "w"), indent=1, default=float)
    R["phase"] = phase

    # E1b-e in two regimes: fast attacker (kappa=1) and slow attacker (kappa=0.2)
    taus = np.logspace(-2, 2, 25 if a.quick else 60)
    for regime, kap in (("fast", 1.0), ("slow", 0.2)):
      R.setdefault("E1b", {})[regime] = {}
      for key in ("E1c", "E1d", "E1e"):
          R.setdefault(key, {})[regime] = {}
      for name, G in games(kappa=kap).items():
          if G is None:
              continue
          rows = sweep_tau(G, taus)
          eps = find_eps(G, rows)
          if name == "G2":
              m, v = unpack(np.array(rows[0]["z"]), 2)
              vs = v[0]; a_, c_ = 2 * G.kappa, G.eta / 2 + G.phi
              analytic = 2 * G.eta * G.kappa * (vs - G.vmin[0]) / ((G.rho + 2 * G.kappa) * ((a_ - c_) / 2) ** 2)
          else:
              analytic = None
          checks = []
          for r in rows[:: (3 if a.quick else 6)]:
              d = dmd_check(G.with_(tau=r["tau"]), r["z"])
              checks.append(dict(tau=r["tau"], dmd_rel_err_slowest=d["dmd_err"],
                                 jac_slowest=[[x.real, x.imag] for x in d["jac"]]))
          R["E1b"][regime][name] = dict(sweep=[{k: v for k, v in r.items() if k != "z"} for r in rows],
                                eps=eps, analytic_tau_ep=analytic, nonlinear_checks=checks)
          print(f"E1b {regime} {name}: {len(eps)} EP(s) {[round(e['tau_ep'], 5) for e in eps]}"
                + (f" analytic {analytic:.6f}" if analytic else "") + f"  {time.time()-t0:.0f}s", flush=True)

          if not eps:
              continue
          # E1c ─ sqrt-eps response at the (first dominant, else first) EP vs away
          ep = next((e for e in eps if e["dominant"]), eps[0])
          z_near = np.array(min(rows, key=lambda r: abs(np.log(r["tau"] / ep["tau_ep"])))["z"])
          E = np.random.default_rng(1).normal(size=(len(z_near), len(z_near)))
          eg = np.logspace(-9, -4, 11)
          sl = {}
          for lab, f in (("at_ep", 1.0), ("x0.3", 0.3), ("x3", 3.0)):
              J, _, _ = J_at(G.with_(tau=ep["tau_ep"] * f), z_near)
              sl[lab] = loglog_slope(eg, eps_response(J, E, eg))
          R["E1c"][regime][name] = dict(tau_ep=ep["tau_ep"], slopes=sl)

          # E1d ─ attacker leverage vs distance to EP
          lev = []
          for f in np.concatenate([np.logspace(-1, 1, 9 if a.quick else 17), [0.99, 0.999, 1.001, 1.01]]):
              la, ld = leverage(G.with_(tau=ep["tau_ep"] * f), z_near)
              lev.append(dict(tau_over_tau_ep=float(f), rate_leverage=la, spectral_leverage=ld))
          lev.sort(key=lambda d: d["tau_over_tau_ep"])
          R["E1d"][regime][name] = lev

          # E1e ─ schedules (skip G2: symmetric, schedule-trivial)
          if name != "G2":
              te = ep["tau_ep"]
              rate = max(rows[0]["decay"], 1e-3)
              T = min(40.0 / rate, 400.0); dt = 0.02 if G.M > 5 else 0.01
              Tp = 4.0 / rate
              sched = {f"fixed_x{f:g}": (lambda t, f=f: te * f) for f in (0.1, 0.3, 1.0, 3.0, 10.0)}
              sched["otto_0.3_3"] = lambda t: te * (0.3 if int(t / Tp) % 2 == 0 else 3.0)
              sched["otto_0.1_10"] = lambda t: te * (0.1 if int(t / Tp) % 2 == 0 else 10.0)
              sched["anneal_10_to_0.1"] = lambda t: te * 10 ** (1 - 2 * min(t / (0.7 * T), 1))
              res = {k: run_schedule(G.with_(tau=te), fn, T, dt) for k, fn in sched.items()}
              R["E1e"][regime][name] = dict(tau_ep=te, T=T, half_period=Tp, results=res)
          print(f"  E1c/d/e {regime} {name} done {time.time()-t0:.0f}s", flush=True)
          json.dump(R, open(os.path.join(a.out, "e1.json"), "w"), indent=1, default=float)
    json.dump(R, open(os.path.join(a.out, "e1.json"), "w"), indent=1, default=float)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
