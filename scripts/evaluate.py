"""Evaluate trained runs (and a non-learned robust-threshold baseline) on fixed test sets.

  python scripts/evaluate.py runs/game_s0 runs/fixed_aug_s0 ...     -> <run>/eval_<ckpt>.json
  python scripts/evaluate.py THRESHOLD --label seltmann
Env/flags: --ckpt final|best (final = primary, no model selection), --device auto.
Test sets are built once per label mode (data/testsets_<label>.pkl) so every
method sees the same traces; both label modes use identical traces.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fcsr.artifacts import (CATALOGUE, HELDOUT, SELTMANN, Bank, Template,  # noqa: E402
                            catalogue_hash, make_eval_set)

# Test-set cache key: includes a hash of every template definition, so a change
# to the catalogue (e.g. v4's bank-calibrated "relative" scales) can never be
# scored on stale cached test sets again. (Tiers 5-7 were, for the 6 dim sets.)
TESTSET_VERSION = catalogue_hash(list(CATALOGUE) + list(HELDOUT) + [Template("id")])
from fcsr.metrics import downstream_errors, seg_metrics  # noqa: E402
from fcsr.model import UNet1D  # noqa: E402

DOWNSTREAM = ("id", "dim", "ho_c3", "ho_c0003")
ID_TPL = Template("id")          # Seltmann mixture: 3 base groups, scale 5000-10000


def build_testsets(bank, label, n_id, n_per, path):
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    sets = {"id": make_eval_set(bank, ID_TPL, "test", n_id, 77, keep_raw=True, label=label)}
    for j, t in enumerate(CATALOGUE + HELDOUT):
        if t in SELTMANN:
            continue
        if any(g not in bank.clu for g in t.groups):
            print(f"skipping {t.name}: cluster group(s) {t.groups} not in this bank", flush=True)
            continue
        sets[t.name] = make_eval_set(bank, t, "test", n_per, 100 + j,
                                     keep_raw=t.name in DOWNSTREAM, label=label)
    pickle.dump(sets, open(path, "wb"))
    return sets


@torch.no_grad()
def predict(model, x, device, bs=8):
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(x[i:i + bs]).to(device))).cpu().numpy()
                           for i in range(0, len(x), bs)])[:, 0]


def eval_probs(sets, prob_fn):
    res = {}
    for name, s in sets.items():
        p = prob_fn(s["x"])
        m = seg_metrics(p, s["y"][:, 0])
        r = dict(dice=m["dice"], prec=m["prec"], sens=m["sens"], dice_per_trace=m["dice_per_trace"].tolist(),
                 vis=float(np.mean([i["vis_frac"] for i in s["info"]])))
        if "raw" in s:
            d = downstream_errors(s["raw"], s["mol"], p, [i["D_mol"] for i in s["info"]])
            r["taud_relerr_corr"] = d["rel_err_corr"].tolist()
            r["taud_relerr_uncorr"] = d["rel_err_uncorr"].tolist()
        res[name] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpt", default=os.environ.get("CKPT", "final"))
    ap.add_argument("--label", default=None, help="only for THRESHOLD; runs use their training label")
    ap.add_argument("--bank", default="data/bank_zenodo.npz", help="only for THRESHOLD; runs use their training bank")
    ap.add_argument("--n-id", type=int, default=150)
    ap.add_argument("--n-per", type=int, default=60)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(2)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    banks, cache = {}, {}

    def sets_for(bank_path, label):
        """Test sets are tied to the bank a run was trained on (data/bank_X.npz ->
        data/testsets_X_<label>.pkl), so runs on the same bank share identical traces."""
        key = (bank_path, label)
        if key not in cache:
            if bank_path not in banks:
                banks[bank_path] = Bank(bank_path)
            stem = os.path.join(os.path.dirname(bank_path),
                                os.path.basename(os.path.splitext(bank_path)[0]).replace("bank", "testsets", 1))
            path = f"{stem}_{label}_{TESTSET_VERSION}.pkl"
            cache[key] = build_testsets(banks[bank_path], label, a.n_id, a.n_per, path)
        return cache[key]

    for run in a.runs:
        if run == "THRESHOLD":
            label = a.label or "seltmann"
            sets = sets_for(a.bank, label)
            bank = banks[a.bank]
            vs = make_eval_set(bank, ID_TPL, "val", 60, 4242, label=label)
            grid = np.arange(0.5, 60, 0.5)
            best = max(grid, key=lambda th: seg_metrics((vs["x"][:, 0] > th).astype(float), vs["y"][:, 0])["dice"])
            res = eval_probs(sets, lambda x: (x[:, 0] > best).astype(float))
            tag = os.path.basename(os.path.splitext(a.bank)[0])
            out = f"runs/threshold_{tag}_{label}"
            os.makedirs(out, exist_ok=True)
            json.dump(dict(threshold=float(best), results=res), open(f"{out}/eval_final.json", "w"))
            print(out, best, {k: round(v["dice"], 3) for k, v in res.items()}, flush=True)
            continue
        args = json.load(open(os.path.join(run, "train_log.json")))["args"]
        model = UNet1D(args["levels"], args["ff"], 2, args["norm"], args["max_filters"]).to(device)
        model.load_state_dict(torch.load(os.path.join(run, f"{a.ckpt}.pt"), map_location=device))
        res = eval_probs(sets_for(args.get("bank", a.bank), args.get("label", "seltmann")),
                         lambda x: predict(model, x, device, a.bs))
        json.dump(dict(results=res, label=args.get("label", "seltmann"), testset_version=TESTSET_VERSION),
                  open(os.path.join(run, f"eval_{a.ckpt}.json"), "w"))
        print(run, {k: round(v["dice"], 3) for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
