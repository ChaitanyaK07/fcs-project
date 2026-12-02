"""E3 analysis: does the MFG theory predict where the real FCS training loop changes regime?

  python experiments/e3_analyze.py runs_gpu/zenodo_v4/seltmann --out results/e3

For every MFG-follower run (const tau): fit the defender-response model
  D_j(t+1) - D_j(t) = -eta y_j (D_j - Dmin_j) + phi (Dmax_j - D_j)
on its own solves, build the calibrated finite-state MFG, and compute
  * predicted closed-loop spectrum at that tau, predicted tau_EP(s);
  * empirical spectrum of the real loop (DMD on y and D, PCA-reduced);
Then compare predicted vs empirical oscillation across the tau sweep, and
report the schedule arms (const / otto / anneal) side by side.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from epgame.mfg import MFGParams, equilibrium, rhs_z  # noqa: E402
from epgame.spectral import jacobian, locate_ep, n_complex, spectrum  # noqa: E402
from fcsr.game import empirical_spectrum  # noqa: E402


PREDICT_EPS = True


def load(run):
    L = json.load(open(os.path.join(run, "train_log.json")))
    S = [json.loads(l) for l in open(os.path.join(run, "solves.jsonl"))]
    return L, S


def fit_defender(S, M, warm_epochs=4):
    S = [s for s in S if s["epoch"] >= warm_epochs]
    D = np.array([s["D"][:M] for s in S]); Y = np.array([s["y"][:M] for s in S])
    feas = Y.sum(0) > 0
    vmin, vmax = D.min(0), D.max(0)
    X, T = [], []
    for t in range(len(D) - 1):
        X.append(np.stack([-Y[t] * (D[t] - vmin), vmax - D[t]], 1)[feas]); T.append((D[t + 1] - D[t])[feas])
    X, T = np.concatenate(X), np.concatenate(T)
    coef = np.linalg.lstsq(X, T, rcond=None)[0]
    r2 = 1 - ((T - X @ coef) ** 2).sum() / ((T - T.mean()) ** 2).sum()
    c = np.array(S[-1]["c"][:M])
    return dict(eta=float(max(coef[0], 1e-4)), phi=float(max(coef[1], 1e-4)), r2=float(r2),
                v0=vmax[feas], vmin=vmin[feas], c=c[feas], D=D, Y=Y)


def predicted(fit, kappa, rho, tau):
    P = MFGParams(v0=fit["v0"], c=fit["c"], vmin=fit["vmin"], kappa=kappa, rho=rho,
                  eta=fit["eta"], phi=fit["phi"], tau=tau)
    z, res = equilibrium(P)
    J = jacobian(lambda q: rhs_z(q, P), z)
    w, K = spectrum(J)

    def J_of(t):
        Pt = P.with_(tau=t)
        zz, _ = equilibrium(Pt, z0=z)
        return jacobian(lambda q: rhs_z(q, Pt), zz)
    eps = []
    if PREDICT_EPS:
        # coarse grid in the GPU-relevant range only (tau < 0.003 is stiff and slow)
        grid = np.logspace(np.log10(0.003), 0, 12)
        nc = [n_complex(np.linalg.eigvals(J_of(t))) for t in grid]
        for i in range(len(grid) - 1):
            if nc[i] != nc[i + 1]:
                e = locate_ep(J_of, grid[i], grid[i + 1], tol=1e-3)
                if e:
                    eps.append(float(e))
    return dict(n_complex=n_complex(w), slowest=[float(w[0].real), float(w[0].imag)],
                petermann_max=float(K.max()), tau_eps=eps, eq_residual=res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/e3")
    ap.add_argument("--no-eps", action="store_true",
                    help="skip the tau_EP scan per run (spectrum at the run's own tau is still computed)")
    a = ap.parse_args()
    global PREDICT_EPS
    PREDICT_EPS = not a.no_eps
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for run in sorted(glob.glob(os.path.join(a.root, "*_s*"))):
        if not os.path.isdir(run) or not os.path.exists(os.path.join(run, "solves.jsonl")):
            continue
        L, S = load(run)
        args = L["args"]
        if args.get("follower") != "mfg":
            continue
        M = len(S[0]["D"])
        fit = fit_defender(S, M)
        emp = empirical_spectrum(fit["Y"], fit["D"])
        # noise floor: DMD on time-shuffled trajectories (dynamics destroyed). The
        # real loop's oscillation counts only if its slowest mode is complex AND it
        # beats the surrogate distribution.
        if emp:
            rng = np.random.default_rng(0)
            sur = []
            for _ in range(50):
                o = rng.permutation(len(fit["Y"]))
                e = empirical_spectrum(fit["Y"][o], fit["D"][o])
                if e:
                    sur.append(e["eig"][0])
            slow = emp["eig"][0]
            emp["slowest_complex"] = abs(slow[1]) > 1e-6
            emp["slowest_decay"] = -slow[0]
            emp["surrogate_p_slower"] = float(np.mean([-x[0] <= -slow[0] for x in sur])) if sur else None
            emp["surrogate_frac_slowest_complex"] = float(np.mean([abs(x[1]) > 1e-6 for x in sur])) if sur else None
        row = dict(run=os.path.basename(run), schedule=args["tau_schedule"], tau=args["mfg_tau"],
                   fit_eta=fit["eta"], fit_phi=fit["phi"], fit_r2=fit["r2"], empirical=emp)
        if args["tau_schedule"] == "const":
            row["predicted"] = predicted(fit, args["mfg_kappa"], args["mfg_rho"], args["mfg_tau"])
        ev = os.path.join(run, "eval_final.json")
        if os.path.exists(ev):
            R = json.load(open(ev))["results"]
            row["dice"] = {k: R[k]["dice"] for k in R}
        rows.append(row)
        print(row["run"], row["schedule"], row["tau"], "fit R2 %.3f" % fit["r2"],
              "| emp slowest complex", emp and emp["slowest_complex"],
              "(surrogate %.2f)" % (emp["surrogate_frac_slowest_complex"] if emp else float("nan")),
              "| pred complex", row.get("predicted", {}).get("n_complex"),
              "pred tau_EP", row.get("predicted", {}).get("tau_eps"), flush=True)
    json.dump(rows, open(os.path.join(a.out, "e3.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
