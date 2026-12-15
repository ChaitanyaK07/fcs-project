"""Write GPU job lists (one train command per line) for configs/run_jobs.sh.

  python configs/gen_jobs.py      -> configs/jobs_zenodo_tier{1..4}.txt, runs under runs_gpu/zenodo/<label>/
(bank = data/bank_zenodo.npz, built by scripts/bank_from_zenodo.py)

tier1  main comparison, Seltmann labels, 5 seeds:
       baseline | fixed_aug | game (LP + Cesàro, v3) | game KL-DRO | game Hedge
tier2  game ablations, Seltmann labels, 3 seeds:
       no oracle | no visibility cost | no Cesàro | per-epoch LP (pilot-style) |
       BatchNorm (baseline + game)
tier3  tier1 arms again with physical (downstream-valid) labels, 5 seeds
tier5  exceptional-point study (v4 visibility-fixed catalogue), 3 seeds:
       MFG follower at tau 0.01/0.03/0.1/0.3, Otto schedule (0.01<->0.3), anneal,
       and v4 references baseline / fixed_aug / game (LP)
tier6  MFG follower at kappa = 0.1, tau 0.005/0.02/0.05/0.1, 3 seeds
tier7  coverage vs worst case, 3 seeds: fixed_aug over visible templates only;
       LP game and MFG followers mixed 25-50% with uniform coverage
tier8  confirmation: seeds 3-4 for fixed_aug_feas, game, game_mix0.5, mfg_tau0.1
tier9  physical (tail-covering) labels: baseline, fixed_aug_feas, game x 3 seeds
tier10 downstream-payoff game (resid, tau) x 5 seeds, + seeds 3-4 of fixed_aug_feas and game
tier4  game hyperparameter sweep, Seltmann labels, 3 seeds:
       lam 0.3 / 0.7, eps_A 0 / 0.05, w_vis 0.5 / 2, lp-every 20 / 150, visibility-only cost
"""
import argparse
import os

GPU = ("--ff 64 --max-filters 512 --levels 5 --norm group --crop 16384 --batch 8 "
       "--epochs 40 --steps 250 --lr 1e-3 --amp --workers 6 --threads 4 "
       "--lp-every 50 --probe-n 16 --probe-crop 8192 --oracle-every 5 "
       "--oracle-particles 12 --oracle-iters 8 --val-n 24 --eval-bs 16 --lam-warmup 4")
SEEDS5, SEEDS3 = range(5), range(3)

MAIN = {
    "baseline": "--arm baseline",
    "fixed_aug": "--arm fixed_aug",
    "game": "--arm game --follower lp",
    "dro": "--arm game --follower kl_dro --oracle-every 0",
    "hedge": "--arm game --follower hedge",
}
ABL = {
    "game_nooracle": "--arm game --follower lp --oracle-every 0",
    "game_novis": "--arm game --follower lp --w-vis 0",
    "game_nocesaro": "--arm game --follower lp --no-cesaro",
    "game_epochlp": "--arm game --follower lp --no-cesaro --lp-every 250 --lam-warmup 0",
    "baseline_bn": "--arm baseline --norm batch",
    "game_bn": "--arm game --follower lp --norm batch",
}
# tier 5: exceptional-point study in the real loop (visibility-fixed v4 catalogue)
EP = {
    **{f"mfg_tau{t:g}": f"--arm game --follower mfg --mfg-tau {t} --oracle-every 0"
       for t in (0.01, 0.03, 0.1, 0.3)},
    "mfg_otto": "--arm game --follower mfg --tau-schedule otto --tau-lo 0.01 --tau-hi 0.3 --otto-period 10 --oracle-every 0",
    "mfg_anneal": "--arm game --follower mfg --tau-schedule anneal --tau-lo 0.01 --tau-hi 0.3 --oracle-every 0",
    "baseline": "--arm baseline",
    "fixed_aug": "--arm fixed_aug",
    "game": "--arm game --follower lp",
}
# tier 6: slow attacker switching (kappa = 0.1), tau across the EPs the
# FCS-calibrated MFG predicts at 0.007-0.09 (none dominant -> prediction: the
# real loop's slowest mode stays real; oscillation only in faster modes)
EP_SLOW = {f"mfgk01_tau{t:g}": f"--arm game --follower mfg --mfg-kappa 0.1 --mfg-tau {t} --oracle-every 0"
           for t in (0.005, 0.02, 0.05, 0.1)}
# tier 7: coverage vs worst case. Tier 5 showed the game wins the worst visible
# template but loses visible held-out shifts (-0.020) by under-training shot /
# dropout. Arms: a fair uniform baseline (visible templates only) and games that
# mix uniform coverage back in.
COVER = {
    "fixed_aug_feas": "--arm fixed_aug --fixed-feasible",
    "game_mix0.5": "--arm game --follower lp --mix-uniform 0.5",
    "mfg_tau0.03_mix0.25": "--arm game --follower mfg --mfg-tau 0.03 --mix-uniform 0.25 --oracle-every 0",
    "mfg_tau0.03_mix0.5": "--arm game --follower mfg --mfg-tau 0.03 --mix-uniform 0.5 --oracle-every 0",
    "mfg_tau0.01_mix0.5": "--arm game --follower mfg --mfg-tau 0.01 --mix-uniform 0.5 --oracle-every 0",
}
# tier 8: confirmation with seeds 3-4 (-> 5 seeds) for the arms that matter after
# the corrected re-evaluation. Pre-registered primary endpoints: worst held-out
# set (ho_worst) and worst detectable catalogue set (catdet_worst) vs
# fixed_aug_feas; secondary: held-out mean, ID Dice.
CONFIRM = {
    "fixed_aug_feas": COVER["fixed_aug_feas"],
    "game": "--arm game --follower lp",
    "game_mix0.5": COVER["game_mix0.5"],
    "mfg_tau0.1": EP["mfg_tau0.1"],
}
# tier 9: tail-covering (physical) labels. Real-data v2 showed the residual
# transit-time bias is under-segmented dim vesicle signal (every model improves
# monotonically as more is cut), matching the simulator finding that Seltmann
# labels (unscaled cluster > 0.04) miss artifact tails.
PHYS = {
    "baseline": "--arm baseline",
    "fixed_aug_feas": COVER["fixed_aug_feas"],
    "game": "--arm game --follower lp",
}
# tier 10: downstream-payoff game (physical labels). Tier 9: under physical labels
# the Dice-payoff game lost to uniform augmentation, and on real data the gain
# came from coverage, not placement. Here the attacker is scored by downstream
# damage after cut-and-stitch (fcsr/payoff.py): resid = surviving artifact
# variance share, tau = |log tau_D ratio|. 5 seeds each; fixed_aug_feas and the
# Dice game get seeds 3-4 so every comparison is 5 vs 5 (exact permutation
# p can reach 0.008; with 3 vs 3 it cannot go below 0.1).
DOWNSTREAM = {
    "game_resid": "--arm game --follower lp --payoff resid",
    "game_tau": "--arm game --follower lp --payoff tau",
}
SWEEP = {
    "game_lam03": "--arm game --lam 0.3",
    "game_lam07": "--arm game --lam 0.7",
    "game_epsA0": "--arm game --eps-A 0",
    "game_epsA05": "--arm game --eps-A 0.05",
    "game_wvis05": "--arm game --w-vis 0.5",
    "game_wvis2": "--arm game --w-vis 2",
    "game_lp20": "--arm game --lp-every 20",
    "game_lp150": "--arm game --lp-every 150",
    "game_visonly": "--arm game --struct-cost-scale 0",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/bank_zenodo.npz")
    ap.add_argument("--tag", default="zenodo", help="prefix for job files and run roots")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join("runs_gpu", a.tag) if a.tag else "runs_gpu"
    pre = f"jobs_{a.tag}_" if a.tag else "jobs_"

    def line(name, extra, seed, label):
        # later flags override earlier ones in argparse, so per-arm extras go last
        return (f"python scripts/train.py {GPU} --bank {a.bank} --label {label} --seed {seed} "
                f"--out {root}/{label}/{name}_s{seed} {extra}")

    tiers = {
        1: [line(n, e, s, "seltmann") for s in SEEDS5 for n, e in MAIN.items()],
        2: [line(n, e, s, "seltmann") for s in SEEDS3 for n, e in ABL.items()],
        3: [line(n, e, s, "physical") for s in SEEDS5 for n, e in MAIN.items()],
        4: [line(n, e, s, "seltmann") for s in SEEDS3 for n, e in SWEEP.items()],
        5: [line(n, e, s, "seltmann").replace(f"--out {root}/", f"--out {root}_v4/")
            for s in SEEDS3 for n, e in EP.items()],
        6: [line(n, e, s, "seltmann").replace(f"--out {root}/", f"--out {root}_v4/")
            for s in SEEDS3 for n, e in EP_SLOW.items()],
        7: [line(n, e, s, "seltmann").replace(f"--out {root}/", f"--out {root}_v4/")
            for s in SEEDS3 for n, e in COVER.items()],
        8: [line(n, e, s, "seltmann").replace(f"--out {root}/", f"--out {root}_v4/")
            for s in (3, 4) for n, e in CONFIRM.items()],
        9: [line(n, e, s, "physical").replace(f"--out {root}/", f"--out {root}_v4/")
            for s in SEEDS3 for n, e in PHYS.items()],
        10: [line(n, e, s, "physical").replace(f"--out {root}/", f"--out {root}_v4/")
             for s in SEEDS5 for n, e in DOWNSTREAM.items()]
            + [line(n, PHYS[n], s, "physical").replace(f"--out {root}/", f"--out {root}_v4/")
               for s in (3, 4) for n in ("fixed_aug_feas", "game")],
    }
    for k, lines in tiers.items():
        fn = os.path.join(here, f"{pre}tier{k}.txt")
        with open(fn, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"{os.path.relpath(fn)}: {len(lines)} runs -> {root}/")


if __name__ == "__main__":
    main()
