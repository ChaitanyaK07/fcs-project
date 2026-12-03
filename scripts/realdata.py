"""Real-data validation on the Seltmann AF488 .ptu data (read straight from the zips).

Stages (each resumable; outputs under --out):

  inspect    header, photon counts, duration, count rate, channels of a few files
             python scripts/realdata.py inspect --zips Z1.zip Z2.zip
  traces     1 ms traces for every file (parallel CPU)          -> out/traces/*.npz
  predict    artifact masks for every model checkpoint (GPU)    -> out/masks/<model>.npz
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
            continue
        args = json.load(open(os.path.join(run, "train_log.json")))["args"]
        model = UNet1D(args["levels"], args["ff"], 2, args["norm"], args["max_filters"]).to(dev)
        model.load_state_dict(torch.load(os.path.join(run, f"{a.ckpt}.pt"), map_location=dev))
        model.eval()
        probs = {}
        with torch.no_grad():
            for k, tr in traces.items():
                x = torch.from_numpy(robust_scale(tr.astype(np.float64))[None, None]).to(dev)
                probs[k] = torch.sigmoid(model(x)).cpu().numpy()[0, 0].astype(np.float16)
        np.savez_compressed(outp, **probs)
        frac = {g: float(np.mean([np.mean(v >= 0.5) for kk, v in probs.items() if kk.startswith(g)] or [np.nan]))
                for g in ("clean", "artifact")}
        print(f"  {name}: flagged fraction clean {frac['clean']:.4f}  artifact {frac['artifact']:.4f}", flush=True)
    print("PREDICT DONE", flush=True)


def _corr_job(args):
    k, out, bin_s, model_names = args
    d = np.load(os.path.join(out, "traces", k + ".npz"))
    z, m = str(d["zip"]), str(d["member"])
    t, _, _ = photon_times(read_ptu_bytes(z, m))
    fine = bin_times(t, bin_s)
    rows = [dict(file=k, group=k.split("__")[0], model="orig", frac_removed=0.0, **correlate_fit(fine, bin_s))]
    for mn in model_names:
        prob = np.load(os.path.join(out, "masks", mn + ".npz"))[k].astype(np.float32)
        mask = (prob >= 0.5).astype(np.float32)
        cs = cut_and_stitch_fine(fine, mask, bin_s)
        rows.append(dict(file=k, group=k.split("__")[0], model=mn, frac_removed=float(mask.mean()),
                         **correlate_fit(cs, bin_s)))
    return rows


def cmd_correlate(a):
    import pandas as pd
    keys = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.out, "traces", "*.npz")))
    models = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.out, "masks", "*.npz")))
    outp = os.path.join(a.out, "fits.csv")
    done = set(pd.read_csv(outp)["file"]) if os.path.exists(outp) else set()
    todo = [k for k in keys if k not in done]
    print(f"{len(todo)} files to correlate x {len(models) + 1} variants (bin {a.bin_us} us)", flush=True)
    jobs = [(k, a.out, a.bin_us * 1e-6, models) for k in todo]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rows in enumerate(ex.map(_corr_job, jobs, chunksize=1)):
            pd.DataFrame(rows).to_csv(outp, mode="a", header=not os.path.exists(outp), index=False)
            if i % 25 == 0:
                print(f"  correlate {i + 1}/{len(jobs)}", flush=True)
    print("CORRELATE DONE", flush=True)


def cmd_report(a):
    import pandas as pd
    from scipy.stats import ks_2samp
    df = pd.read_csv(os.path.join(a.out, "fits.csv"))
    df["arm"] = df["model"].str.replace(r"_s\d+$", "", regex=True)
    ref = df[(df.group == "clean") & (df.model == "orig")]["tauD_ms"].dropna()
    lo, hi = np.percentile(ref, [5, 95]); med = np.median(ref)
    print(f"clean control (uncorrected): n={len(ref)} tauD median {med*1e3:.1f} us  "
          f"[5-95%: {lo*1e3:.1f}-{hi*1e3:.1f} us]  D median {np.median(df[(df.group=='clean')&(df.model=='orig')]['D_um2_s'].dropna()):.0f} um^2/s")
    rows = []
    for arm, g in df.groupby("arm"):
        for grp in ("clean", "artifact"):
            s = g[g.group == grp]
            td = s["tauD_ms"].dropna()
            if not len(s):
                continue
            if not len(td):
                rows.append(dict(arm=arm, group=grp, n=0, n_failed=len(s), frac_removed=s["frac_removed"].mean()))
                continue
            rows.append(dict(arm=arm, group=grp, n=len(td), n_failed=len(s) - len(td),
                             frac_removed=s["frac_removed"].mean(),
                             tauD_median_us=np.median(td) * 1e3,
                             median_abs_log_ratio=float(np.median(np.abs(np.log(td / med)))),
                             frac_in_clean_5_95=float(np.mean((td >= lo) & (td <= hi))),
                             ks_vs_clean=float(ks_2samp(td, ref).statistic)))
    R = pd.DataFrame(rows).sort_values(["group", "arm"])
    pd.set_option("display.width", 200)
    print(R.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    R.to_csv(os.path.join(a.out, "report.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["inspect", "traces", "predict", "correlate", "report"])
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
    ap.add_argument("--bin-us", type=float, default=1.0, help="fine bin for correlation (us)")
    a = ap.parse_args()
    {"inspect": cmd_inspect, "traces": cmd_traces, "predict": cmd_predict,
     "correlate": cmd_correlate, "report": cmd_report}[a.stage](a)


if __name__ == "__main__":
    main()
