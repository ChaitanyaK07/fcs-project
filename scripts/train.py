"""Train one arm: baseline | fixed_aug | game  (CPU or GPU).

  python scripts/train.py --arm game --seed 0 --out runs/game_s0                 # defaults = v3 game
  python scripts/train.py --arm game --follower kl_dro --out runs/dro_s0          # KL-DRO baseline
  python scripts/train.py --arm game --follower hedge --out runs/hedge_s0

See configs/*.sh for the CPU-pilot and GPU-scale settings.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fcsr.artifacts import (CATALOGUE, SELTMANN, Bank, catalogue_hash,  # noqa: E402
                            make_eval_set, template_from_point)
from fcsr.data import ArtifactStream, MixtureState  # noqa: E402
from fcsr.game import (Follower, ProbeSet, QPSOOracle, empirical_spectrum, loss_vector,  # noqa: E402
                       plausibility, tau_schedule)
from fcsr.metrics import seg_metrics  # noqa: E402
from fcsr.model import UNet1D, bce_dice_loss  # noqa: E402


@torch.no_grad()
def predict(model, x, device, bs=8, amp=False):
    was = model.training
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs]).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    model.train(was)
    return np.concatenate(out)[:, 0]


def damage(model, probe, oracle=None):
    """D_j for the follower. Downstream payoffs are normalised by the catalogue's
    current maximum so they stay O(1) against the plausibility cost as the model
    improves (raw resid damage of a trained model is ~0.01-0.1); the oracle is put
    on the same scale. Dice payoffs are left as they were in tiers 1-9."""
    D = loss_vector(model, probe)
    if probe.kind != "dice":
        m = float(D.max())
        m = m if m > 1e-9 else 1.0
        D = D / m
        if oracle is not None:
            oracle.norm = m
        return D, m
    return D, 1.0


def _pad_to(v, n):
    v = np.asarray(v, float)[:n]
    return np.concatenate([v, np.zeros(n - len(v))])


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["baseline", "fixed_aug", "game"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bank", default="data/bank_zenodo.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="seltmann", choices=["seltmann", "physical"])
    # compute
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (GPU)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers generating artifacts")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    # schedule
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=80, help="leader steps per epoch")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--crop", type=int, default=2048, help="training crop length (16384 = full trace)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    # model
    ap.add_argument("--ff", type=int, default=16)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--max-filters", type=int, default=128)
    ap.add_argument("--norm", default="group", choices=["group", "batch", "none"])
    # leader mixture
    ap.add_argument("--lam", type=float, default=0.5, help="adversarial fraction")
    ap.add_argument("--lam-warmup", type=int, default=2, help="epochs to ramp lam from 0 (game, fixed_aug)")
    # follower
    ap.add_argument("--follower", default="lp", choices=["lp", "hedge", "kl_dro", "mfg"])
    # mean-field follower (Pontryagin / HJB / Kolmogorov) + temperature schedules
    ap.add_argument("--mfg-tau", type=float, default=0.1, help="best-response temperature (const)")
    ap.add_argument("--tau-schedule", default="const", choices=["const", "otto", "anneal"])
    ap.add_argument("--tau-lo", type=float, default=0.03)
    ap.add_argument("--tau-hi", type=float, default=1.0)
    ap.add_argument("--otto-period", type=int, default=10, help="solves per Otto stroke")
    ap.add_argument("--mfg-kappa", type=float, default=0.5)
    ap.add_argument("--mfg-rho", type=float, default=0.5)
    ap.add_argument("--mfg-dt", type=float, default=1.0)
    ap.add_argument("--spectrum-window", type=int, default=60, help="solves used for the online DMD spectrum")
    ap.add_argument("--no-cesaro", action="store_true")
    ap.add_argument("--eps-A", type=float, default=0.02)
    ap.add_argument("--hedge-eta", type=float, default=2.0)
    ap.add_argument("--dro-tau", type=float, default=0.1)
    ap.add_argument("--floor", type=float, default=0.0)
    ap.add_argument("--w-vis", type=float, default=1.0, help="plausibility weight on invisible labels")
    ap.add_argument("--mix-uniform", type=float, default=0.0,
                    help="game: play (1-b)*y + b*uniform over feasible templates (coverage vs worst case)")
    ap.add_argument("--fixed-feasible", action="store_true",
                    help="fixed_aug: uniform over templates whose val visibility >= --vis-min only")
    ap.add_argument("--vis-min", type=float, default=0.7,
                    help="hard floor: templates whose labelled points are < this fraction visible "
                         "are removed from the attacker's action set (0 = off)")
    ap.add_argument("--struct-cost-scale", type=float, default=1.0,
                    help="scale on hand-set template costs (0 = visibility-only plausibility)")
    ap.add_argument("--lp-every", type=int, default=20, help="re-solve follower every k leader steps")
    ap.add_argument("--probe-n", type=int, default=16)
    ap.add_argument("--payoff", default="dice", choices=["dice", "resid", "tau"],
                    help="what D_j measures: segmentation loss, or downstream damage (fcsr/payoff.py)")
    ap.add_argument("--probe-crop", type=int, default=4096)
    # oracle
    ap.add_argument("--oracle-every", type=int, default=3, help="QPSO double-oracle round every k epochs (0=off)")
    ap.add_argument("--oracle-margin", type=float, default=0.02)
    ap.add_argument("--oracle-particles", type=int, default=10)
    ap.add_argument("--oracle-iters", type=int, default=6)
    # validation
    ap.add_argument("--val-n", type=int, default=12)
    ap.add_argument("--eval-bs", type=int, default=8)
    return ap.parse_args()


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp = a.amp and device.type == "cuda"
    if amp and not torch.cuda.is_bf16_supported():
        print("bf16 not supported on this GPU (pre-Ampere): running fp32", flush=True)
        amp = False
    os.makedirs(a.out, exist_ok=True)

    bank = Bank(a.bank)
    cat = list(CATALOGUE)
    templates = list(cat)                     # leader-side mirror of catalogue + oracle templates
    is_base = lambda tl: np.array([1.0 if t in SELTMANN else 0.0 for t in tl])
    state = MixtureState(len(cat))
    state.set_weights(is_base(cat) / is_base(cat).sum())

    ds = ArtifactStream(bank, cat, state, "train", a.crop, a.label, seed=a.seed)
    loader = DataLoader(ds, batch_size=a.batch, num_workers=a.workers,
                        pin_memory=device.type == "cuda", persistent_workers=a.workers > 0,
                        prefetch_factor=2 if a.workers > 0 else None)
    it = iter(loader)

    model = UNet1D(a.levels, a.ff, 2, a.norm, a.max_filters).to(device)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=a.wd)
    total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - min(s, total) / total) * 0.99 + 0.01)

    val_sets = [make_eval_set(bank, t, "val", a.val_n, 900 + j, label=a.label) for j, t in enumerate(cat)]
    val_vis = [float(np.mean([i["vis_frac"] for i in vs["info"]])) for vs in val_sets]
    print("bank scale_ref %.3f | val visibility per template: %s" % (
        bank.scale_ref, {t.name: round(v, 2) for t, v in zip(cat, val_vis)}), flush=True)
    game = a.arm == "game"
    if game:
        n_solves = a.epochs * a.steps // a.lp_every + 1
        tfn = tau_schedule(a.tau_schedule, a.mfg_tau, a.tau_lo, a.tau_hi, a.otto_period, n_solves)
        follower = Follower(a.follower, a.eps_A, not a.no_cesaro, a.hedge_eta, a.dro_tau, a.floor,
                            tau_fn=tfn, mfg_kappa=a.mfg_kappa, mfg_rho=a.mfg_rho, mfg_dt=a.mfg_dt)
        traj_y, traj_D = [], []
        probe = ProbeSet(bank, a.probe_n, a.probe_crop, a.label, device, kind=a.payoff)
        for t in cat:
            probe.add(t)
        oracle = QPSOOracle(bank, a.label, device, a.w_vis, crop=a.probe_crop,
                            particles=a.oracle_particles, iters=a.oracle_iters,
                            seed=a.seed, struct_scale=a.struct_cost_scale,
                            vis_min=a.vis_min, kind=a.payoff) if a.oracle_every else None

    log_f = open(os.path.join(a.out, "history.jsonl"), "w")
    solves_f = open(os.path.join(a.out, "solves.jsonl"), "w")
    hist, best, step = [], (-1.0, None), 0
    y_cur = None
    for ep in range(a.epochs):
        t0 = time.time()
        rec = {"epoch": ep}
        lam_t = a.lam * (min(1.0, ep / a.lam_warmup) if a.lam_warmup > 0 else 1.0)
        rec["lam"] = lam_t
        base_w = is_base(templates) / is_base(templates).sum()

        if game and oracle and ep > 0 and ep % a.oracle_every == 0:
            D, _ = damage(model, probe, oracle)
            A = D - plausibility(templates, probe.vis, a.w_vis, a.struct_cost_scale)
            p, t_new, v_search, v_fresh, q = oracle.search(model, ep)
            o = dict(params=t_new.key(), payoff_search=v_search, payoff_fresh=v_fresh,
                     best_catalogue_A=float(A.max()), gap=float(v_fresh - A.max()), queries=q,
                     added=False)
            if v_fresh > A.max() + a.oracle_margin:
                k = state.add_point(p)
                templates.append(template_from_point(p, name=f"oracle{k}"))
                probe.add(templates[-1])
                o["added"] = True
            rec["oracle"] = o
            base_w = is_base(templates) / is_base(templates).sum()

        if a.arm == "baseline":
            state.set_weights(base_w)
        elif a.arm == "fixed_aug":
            u = np.ones(len(cat))
            if a.fixed_feasible:
                u = np.array([1.0 if (v >= a.vis_min or t in SELTMANN) else 0.0 for t, v in zip(cat, val_vis)])
            state.set_weights((1 - lam_t) * base_w + lam_t * u / u.sum())

        losses, n_tpl = [], np.zeros(len(templates) + 64)
        for s in range(a.steps):
            if game and step % a.lp_every == 0:
                D, dnorm = damage(model, probe)
                c = plausibility(templates, probe.vis, a.w_vis, a.struct_cost_scale)
                feas = (np.array(probe.vis) >= a.vis_min) | (is_base(templates) > 0)
                y_cur, diag = follower.update(D, D - c, feas)
                traj_y.append(_pad_to(y_cur, len(cat))); traj_D.append(_pad_to(D, len(cat)))
                y_play = y_cur
                if a.mix_uniform > 0:
                    uF = feas / feas.sum()
                    y_play = (1 - a.mix_uniform) * y_cur + a.mix_uniform * uF
                state.set_weights((1 - lam_t) * base_w + lam_t * y_play)
                solves_f.write(json.dumps(dict(step=step, epoch=ep, D=D.round(4).tolist(),
                                               c=c.round(4).tolist(), y=y_cur.round(4).tolist(),
                                               dnorm=round(dnorm, 6),
                                               **diag)) + "\n")
            xb, yb, jb = next(it)
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(xb)
            loss = bce_dice_loss(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step(); sched.step(); step += 1
            losses.append(float(loss.detach()))
            np.add.at(n_tpl, jb.numpy(), 1)
        solves_f.flush()
        rec["train_loss"] = float(np.mean(losses))
        rec["template_counts"] = n_tpl[:len(templates)].astype(int).tolist()
        if game and len(traj_y) >= 18:
            W = a.spectrum_window
            sp = empirical_spectrum(np.array(traj_y[-W:]), np.array(traj_D[-W:]))
            if sp:
                rec["empirical_spectrum"] = sp
        if game:
            rec.update(y=np.round(y_cur, 4).tolist(), catalogue=[t.name for t in templates],
                       catalogue_hash=catalogue_hash(templates), **{k: v for k, v in diag.items()})

        # collapse-aware selection (shield.py pattern), fixed catalogue only
        dices = [seg_metrics(predict(model, vs["x"], device, a.eval_bs, amp), vs["y"][:, 0])["dice"]
                 for vs in val_sets]
        d_base = float(np.mean(dices[:len(SELTMANN)]))
        det = [d for d, v in zip(dices, val_vis) if v >= a.vis_min] or dices
        score = 0.5 * (d_base + float(np.min(det)))
        rec.update(val_dice=np.round(dices, 4).tolist(), val_base=d_base, val_worst=float(np.min(det)),
                   score=score, sec=time.time() - t0)
        if score > best[0]:
            best = (score, ep)
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        hist.append(rec)
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        short = {k: (round(rec[k], 4) if isinstance(rec[k], float) else rec[k])
                 for k in ("epoch", "lam", "train_loss", "val_base", "val_worst", "score", "sec")}
        if game:
            short.update(value=round(diag["value"], 4), expl=round(diag["exploitability"], 4),
                         H=round(diag["entropy"], 3), drift=round(diag.get("drift", 0.0), 4))
            if "tau" in diag:
                short["tau"] = round(diag["tau"], 4)
            if "empirical_spectrum" in rec:
                short["n_cplx"] = rec["empirical_spectrum"]["n_complex"]
        print(json.dumps(short), flush=True)
        if "oracle" in rec:
            print("  oracle:", json.dumps({k: rec["oracle"][k] for k in
                                           ("payoff_search", "payoff_fresh", "gap", "added")}), flush=True)

    torch.save(model.state_dict(), os.path.join(a.out, "final.pt"))
    json.dump(dict(args=vars(a), history=hist, best_epoch=best[1], best_score=best[0],
                   device=str(device)), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
