"""Real-data validation on the Seltmann AF488 .ptu data (read straight from the zips).

Stages (each resumable; outputs under --out):

  inspect    header, photon counts, duration, count rate, channels of a few files
             python scripts/realdata.py inspect --zips Z1.zip Z2.zip
  traces     1 ms traces for every file (parallel CPU)          -> out/traces/*.npz
  predict    artifact masks for every model checkpoint (GPU)    -> out/masks/<model>.npz
  dilate     control: widen existing masks by +-W ms (max filter on the probability)
             python scripts/realdata.py dilate --src results/realdata/masks \
                 --models "fixed_aug_feas_s[0-2]" --widths 5 15 40 --out results/realdata_dil
             -> out/masks/dil<W>_<model>.npz (correlate/report then treat each as a model)
  correlate  fine-binned cut-and-stitch + correlation + fit (parallel CPU) -> out/fits.csv
  report     tau_D / D distributions: clean control vs artifact data, per model

Default zips (Sri's cluster): ~/fluotracify_full/data/applied/2019-11-FCS-TCSPC-*-primary-data.zip
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fcsr.realdata import (bin_times, correlate_fit, cut_and_stitch_fine, list_ptu,  # noqa: E402
                           photon_times, read_ptu_bytes)

DEFAULT_ZIPS = [os.path.expanduser("~/fluotracify_full/data/applied/2019-11-FCS-TCSPC-no-artifacts-AF488-primary-data.zip"),
                os.path.expanduser("~/fluotracify_full/data/applied/2019-11-FCS-TCSPC-peak-artifacts-AF488-and-DiO-LUVs-primary-data.zip")]


def group_of(zip_path):
    z = os.path.basename(zip_path).lower()
    return "clean" if "no-artifact" in z else "artifact"


def file_key(zip_path, member):
    return group_of(zip_path) + "__" + os.path.splitext(os.path.basename(member))[0].replace(" ", "_")


def all_members(zips, max_files):
    out = []
    for z in zips:
        ms = list_ptu(z)
        if max_files:
            ms = ms[:max_files]
        out += [(z, m) for m in ms]
    return out


# ── stages ────────────────────────────────────────────────────────────────

def cmd_inspect(a):
    for z in a.zips:
        ms = list_ptu(z)
        print(f"\n== {os.path.basename(z)}: {len(ms)} .ptu files ({group_of(z)})")
        for m in ms[: a.n]:
            t, ch, info = photon_times(read_ptu_bytes(z, m))
            dur = t.max() - t.min()
            tr = bin_times(t, 1e-3)
            print(f"  {os.path.basename(m)}")
            print(f"    T3={info['t3']} res={info['global_resolution']:.3g}s records={info['n_records']} "
                  f"photons={info['n_photons']} channels={info['channels']}")
            print(f"    duration {dur:.2f}s  rate {info['n_photons']/dur/1e3:.1f} kHz  "
                  f"1ms trace: len {len(tr)} mean {tr.mean():.1f} median {np.median(tr):.1f} "
                  f"max {tr.max():.0f} (max/median {tr.max()/max(np.median(tr),1):.1f})")


def _trace_job(args):
    z, m, out = args
    k = file_key(z, m)
    p = os.path.join(out, "traces", k + ".npz")
    if os.path.exists(p):
        return k, "cached"
    t, ch, info = photon_times(read_ptu_bytes(z, m))
    tr = bin_times(t, 1e-3)
    np.savez_compressed(p, trace_1ms=tr.astype(np.float32), info=json.dumps(info), zip=z, member=m)
    return k, len(tr)


def cmd_traces(a):
    os.makedirs(os.path.join(a.out, "traces"), exist_ok=True)
    jobs = [(z, m, a.out) for z, m in all_members(a.zips, a.max_files)]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (k, r) in enumerate(ex.map(_trace_job, jobs, chunksize=2)):
            if i % 25 == 0:
                print(f"  traces {i + 1}/{len(jobs)} {k}: {r}", flush=True)
    print("TRACES DONE", flush=True)


def cmd_predict(a):
    import torch
    from fcsr.artifacts import robust_scale
    from fcsr.model import UNet1D
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.out, "traces", "*.npz")))
    traces = {os.path.basename(f)[:-4]: np.load(f)["trace_1ms"] for f in files}
    runs = sorted(r for pat in a.runs for r in glob.glob(pat) if os.path.exists(os.path.join(r, f"{a.ckpt}.pt")))
    print(f"{len(traces)} traces, {len(runs)} model checkpoints on {dev}", flush=True)
    for run in runs:
        name = os.path.basename(run.rstrip("/"))
        outp = os.path.join(a.out, "masks", f"{name}.npz")
        if os.path.exists(outp):
            with np.load(outp) as old:
                prev = str(old["__run__"]) if "__run__" in old else None
            same = (prev == os.path.abspath(run)) if prev else ("/seltmann/" in run)
            if same:
                continue
            raise SystemExit(f"{outp} was written by another run ({prev or 'a seltmann run'}), not {run}. "
                             f"Use a separate --out (symlink its traces/ dir) for this set of runs.")
        args = json.load(open(os.path.join(run, "train_log.json")))["args"]
        model = UNet1D(args["levels"], args["ff"], 2, args["norm"], args["max_filters"]).to(dev)
        model.load_state_dict(torch.load(os.path.join(run, f"{a.ckpt}.pt"), map_location=dev))
        model.eval()
        probs = {}
        with torch.no_grad():
            for k, tr in traces.items():
                x = torch.from_numpy(robust_scale(tr.astype(np.float64))[None, None]).to(dev)
                probs[k] = torch.sigmoid(model(x)).cpu().numpy()[0, 0].astype(np.float16)
        np.savez_compressed(outp, __run__=np.array(os.path.abspath(run)), **probs)
        frac = {g: float(np.mean([np.mean(v >= 0.5) for kk, v in probs.items() if kk.startswith(g)] or [np.nan]))
                for g in ("clean", "artifact")}
        print(f"  {name}: flagged fraction clean {frac['clean']:.4f}  artifact {frac['artifact']:.4f}", flush=True)
    print("PREDICT DONE", flush=True)


def _corr_job(args):
    k, out, bin_s, model_names, threshs = args
    d = np.load(os.path.join(out, "traces", k + ".npz"))
    z, m = str(d["zip"]), str(d["member"])
    t, _, _ = photon_times(read_ptu_bytes(z, m))
    fine = bin_times(t, bin_s)
    grp = k.split("__")[0]
    rows = [dict(file=k, group=grp, model="orig", thresh=np.nan, frac_removed=0.0, **correlate_fit(fine, bin_s))]
    for mn in model_names:
        prob = np.load(os.path.join(out, "masks", mn + ".npz"))[k].astype(np.float32)
        for th in threshs:
            mask = (prob >= th).astype(np.float32)
            cs = cut_and_stitch_fine(fine, mask, bin_s)
            rows.append(dict(file=k, group=grp, model=mn, thresh=th, frac_removed=float(mask.mean()),
                             **correlate_fit(cs, bin_s)))
    return rows


def cmd_dilate(a):
    """Matched-coverage control for tier 9: does simply widening a Seltmann-label
    mask reach the physical-label models' real-data error at the same removal?"""
    from scipy.ndimage import maximum_filter1d
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    if not os.path.exists(os.path.join(a.out, "traces")):
        os.symlink(os.path.abspath(os.path.join(a.src, "..", "traces")), os.path.join(a.out, "traces"))
    srcs = sorted(f for pat in a.models for f in glob.glob(os.path.join(a.src, pat + ".npz")))
    print(f"{len(srcs)} source masks x widths {a.widths} ms", flush=True)
    for f in srcs:
        name = os.path.basename(f)[:-4]
        with np.load(f) as z:
            probs = {k: z[k] for k in z.files if k != "__run__"}
        for w in a.widths:
            outp = os.path.join(a.out, "masks", f"dil{w}_{name}.npz")
            if os.path.exists(outp):
                continue
            d = {k: maximum_filter1d(v.astype(np.float32), size=2 * w + 1).astype(np.float16)
                 for k, v in probs.items()}
            np.savez_compressed(outp, __run__=np.array(f"{os.path.abspath(f)}+dil{w}"), **d)
            fr = np.mean([np.mean(v >= min(a.thresh)) for k, v in d.items() if k.startswith("artifact")])
            print(f"  dil{w}_{name}: artifact removed at thr {min(a.thresh)}: {fr:.3f}", flush=True)
    print("DILATE DONE", flush=True)


def cmd_correlate(a):
    import pandas as pd
    keys = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.out, "traces", "*.npz")))
    if a.max_files:
        keys = [k for g in ("clean", "artifact") for k in [x for x in keys if x.startswith(g)][:a.max_files]]
    models = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.out, "masks", "*.npz")))
    outp = os.path.join(a.out, a.fits)
    done = set(pd.read_csv(outp)["file"]) if os.path.exists(outp) else set()
    todo = [k for k in keys if k not in done]
    print(f"{len(todo)} files to correlate x ({len(models)} models x {len(a.thresh)} thresholds + 1) "
          f"(bin {a.bin_us} us) -> {outp}", flush=True)
    jobs = [(k, a.out, a.bin_us * 1e-6, models, a.thresh) for k in todo]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rows in enumerate(ex.map(_corr_job, jobs, chunksize=1)):
            pd.DataFrame(rows).to_csv(outp, mode="a", header=not os.path.exists(outp), index=False)
            if i % 25 == 0:
                print(f"  correlate {i + 1}/{len(jobs)}", flush=True)
    print("CORRELATE DONE", flush=True)


def _perm_p(x, y):
    """Exact two-sample permutation p-value on the difference of means."""
    import itertools
    x, y = np.asarray(x, float), np.asarray(y, float)
    pool = np.r_[x, y]; n = len(x); d = abs(x.mean() - y.mean()); c = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        msk = np.zeros(len(pool), bool); msk[list(idx)] = True
        tot += 1; c += abs(pool[msk].mean() - pool[~msk].mean()) >= d - 1e-12
    return c / tot


def cmd_report(a):
    """Per arm x threshold x fit: agreement of corrected artifact data with the
    clean control (same fit applied to the uncorrected clean recordings).
    Seed-level statistics: per-seed median |log(tau/tau_clean)|, exact permutation
    test vs the reference arm (seeds are the unit of replication, not files)."""
    import pandas as pd
    from scipy.stats import ks_2samp
    df = pd.read_csv(os.path.join(a.out, a.fits))
    if "thresh" not in df:
        df["thresh"] = 0.5
    df["arm"] = df["model"].str.replace(r"_s\d+$", "", regex=True)
    fits = [("1sp_anomalous", "tauD_ms")] + ([("2sp_fast", "tau1_ms")] if "tau1_ms" in df else [])
    rows, lines = [], []
    for fit, col in fits:
        ref = df[(df.group == "clean") & (df.model == "orig")][col].dropna()
        med = np.median(ref); lo, hi = np.percentile(ref, [5, 95])
        lines.append(f"[{fit}] clean control: n={len(ref)} median {med*1e3:.1f} us [5-95%: {lo*1e3:.1f}-{hi*1e3:.1f} us]")
        orig_art = df[(df.group == "artifact") & (df.model == "orig")][col].dropna()
        lines.append(f"[{fit}] artifact uncorrected: median {np.median(orig_art)*1e3:.1f} us")
        seedstat = {}
        for (arm, th), g in df[(df.model != "orig")].groupby(["arm", "thresh"]):
            for grp in ("clean", "artifact"):
                s = g[g.group == grp]; td = s[col].dropna()
                if not len(s):
                    continue
                r = dict(fit=fit, arm=arm, thresh=th, group=grp, n=len(td), n_failed=len(s) - len(td),
                         frac_removed=s["frac_removed"].mean())
                if len(td):
                    err = np.abs(np.log(td / med))
                    r.update(tau_median_us=np.median(td) * 1e3, median_abs_log_ratio=float(np.median(err)),
                             frac_in_clean_5_95=float(np.mean((td >= lo) & (td <= hi))),
                             ks_vs_clean=float(ks_2samp(td, ref).statistic))
                    if "a_fast" in s and col == "tau1_ms":
                        r["a_fast_median"] = float(s["a_fast"].median())
                    if "alpha" in s and col == "tauD_ms":
                        r["alpha_at_bound"] = float((s["alpha"] < 0.601).mean())
                    if grp == "artifact":
                        per_seed = s.assign(err=np.abs(np.log(s[col] / med))).groupby("model")["err"].median()
                        seedstat[(arm, th)] = per_seed.values
                        r.update(seed_mean=float(per_seed.mean()), seed_std=float(per_seed.std()))
                rows.append(r)
        for (arm, th), v in sorted(seedstat.items()):
            refv = seedstat.get((a.ref_arm, th))
            if refv is not None and arm != a.ref_arm and len(v) > 1 and len(refv) > 1:
                lines.append(f"[{fit}] thr {th}: {arm} seeds {np.mean(v):.3f}+-{np.std(v):.3f} vs {a.ref_arm} "
                             f"{np.mean(refv):.3f}+-{np.std(refv):.3f}  exact permutation p={_perm_p(v, refv):.3f}")
    R = pd.DataFrame(rows).sort_values(["fit", "group", "thresh", "arm"])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n".join(lines))
    print(R.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    R.to_csv(os.path.join(a.out, a.fits.replace(".csv", "_report.csv")), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["inspect", "traces", "predict", "dilate", "correlate", "report"])
    ap.add_argument("--zips", nargs="+", default=DEFAULT_ZIPS)
    ap.add_argument("--out", default="results/realdata")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel files; each needs ~1 GB RAM at 1 us bins for ~40 s recordings")
    ap.add_argument("--max-files", type=int, default=0, help="per zip, 0 = all (use e.g. 5 for a dry run)")
    ap.add_argument("--n", type=int, default=2, help="inspect: files per zip")
    ap.add_argument("--runs", nargs="+", default=[
        "runs_gpu/zenodo_v4/seltmann/baseline_s*", "runs_gpu/zenodo_v4/seltmann/fixed_aug_feas_s*",
        "runs_gpu/zenodo_v4/seltmann/game_s*"])
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--src", default="results/realdata/masks", help="dilate: source mask dir")
    ap.add_argument("--models", nargs="+", default=["fixed_aug_feas_s[0-2]"],
                    help="dilate: source mask name globs (without .npz)")
    ap.add_argument("--widths", type=int, nargs="+", default=[5, 15, 40], help="dilate: half-widths in ms")
    ap.add_argument("--bin-us", type=float, default=1.0, help="fine bin for correlation (us)")
    ap.add_argument("--thresh", type=float, nargs="+", default=[0.5], help="prediction thresholds")
    ap.add_argument("--fits", default="fits.csv", help="output/input csv name under --out")
    ap.add_argument("--ref-arm", default="fixed_aug_feas", help="report: arm the others are tested against")
    a = ap.parse_args()
    {"inspect": cmd_inspect, "traces": cmd_traces, "predict": cmd_predict, "dilate": cmd_dilate,
     "correlate": cmd_correlate, "report": cmd_report}[a.stage](a)


if __name__ == "__main__":
    main()
