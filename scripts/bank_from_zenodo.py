"""Build the training bank from the fluotracify Zenodo simulated dataset
(10.5281/zenodo.8074408). It replaces the synthetic bank generator: every
molecule and artifact trace used for training, validation and testing comes
from the Zenodo CSVs.

Input: the three ZIP archives as downloaded (read in place, nothing extracted).
Folders, loose CSVs and ZIPs nested inside ZIPs also work.

    # splits taken from the archive names (must contain train / val / test)
    python scripts/bank_from_zenodo.py /data/zenodo/*.zip --inspect
    python scripts/bank_from_zenodo.py /data/zenodo/*.zip --out data/bank_zenodo.npz

    # archive names don't say the split -> state it explicitly
    python scripts/bank_from_zenodo.py --train A.zip --val B.zip --test C.zip --out data/bank_zenodo.npz

Split precedence: --train/--val/--test flag > archive name > path inside the
archive. A CSV with no split anywhere is an error unless --random-split is
given, so the original splits are never silently reshuffled.

What is extracted from each example (a triplet: trace with artifacts, mask,
clean trace):
    molecule trace         = clean trace
    scaled cluster trace   = trace - clean   (intensity is additive)
    scale                  = boundary value / 0.04   (mask = unscaled cluster > 0.04)
    unit cluster trace     = scaled cluster / scale
so the attacker can recompose artifacts (new scales, nuisances) from real
dataset traces, with exact labels.

Not in the dataset by design: the held-out cluster physics used for the
shift test (D_clust = 3 and 0.003 um^2/s). Those are a few dozen cluster-only
traces, simulated here in seconds (--heldout-n, 0 disables; the held-out
templates that need them are then skipped at evaluation).
"""
import argparse
import io
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fcsr.sim import HELDOUT_CLUSTER_GROUPS, MASK_THRESHOLD, simulate_cluster_trace  # noqa: E402

SPLITS = ("train", "val", "test")
D_RE = re.compile(r"(?:^|[^A-Za-z])D(?:_?mol)?[ _=:-]*([0-9]*\.?[0-9]+(?:e-?[0-9]+)?)", re.I)


# ── locating CSVs (folders, zips, nested zips) ────────────────────────────

def find_split(text):
    p = text.lower()
    for key, sp in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
        if re.search(rf"(^|[^a-z]){key}", p):
            return sp
    return None


def iter_sources(path, forced_split=None, label=None):
    """Yield (display_name, split_or_None, read_bytes_fn) for every CSV under path."""
    label = label or path
    is_path = isinstance(path, str)
    if is_path and os.path.isdir(path):
        for dp, _, fns in os.walk(path):
            for fn in sorted(fns):
                full = os.path.join(dp, fn)
                if fn.lower().endswith((".csv", ".zip")):
                    yield from iter_sources(full, forced_split or find_split(os.path.relpath(full, path)), full)
        return
    if (not is_path) or zipfile.is_zipfile(path):
        zf = zipfile.ZipFile(path)
        outer = forced_split or find_split(os.path.basename(label))
        for name in sorted(zf.namelist()):
            if name.endswith("/") or "__MACOSX" in name:
                continue
            sp = outer or find_split(name)
            if name.lower().endswith(".csv"):
                yield f"{label}::{name}", sp, (lambda z=zf, n=name: z.read(n))
            elif name.lower().endswith(".zip"):
                yield from iter_sources(io.BytesIO(zf.read(name)), sp, f"{label}::{name}")
        return
    if path.lower().endswith(".csv"):
        yield label, forced_split or find_split(label), (lambda p=path: open(p, "rb").read())


def collect(a):
    srcs = []
    for sp in SPLITS:
        for p in getattr(a, sp) or []:
            srcs += list(iter_sources(p, sp))
    for p in a.inputs:
        srcs += list(iter_sources(p))
    if not srcs:
        raise SystemExit("no CSV files found in the given archives/folders")
    return srcs


# ── parsing ───────────────────────────────────────────────────────────────

def find_D(name, header_text, default):
    for txt in (name.split("::")[-1].rsplit("/", 1)[-1], name, header_text):
        m = D_RE.search(txt)
        if m:
            return float(m.group(1))
    if default is None:
        raise SystemExit(f"no diffusion coefficient found for {name}; pass --d-default")
    return default


def read_csv(raw: bytes, header):
    text_head = b"\n".join(raw.split(b"\n", header)[:header]).decode("utf-8", "replace")
    df = pd.read_csv(io.BytesIO(raw), header=header)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    a = df.to_numpy(np.float64)
    if a.shape[0] < a.shape[1]:            # examples as rows -> time first
        a = a.T
    a = a[~np.isnan(a).any(1)]
    keep = [j for j in range(a.shape[1]) if not np.array_equal(a[:, j], np.arange(len(a)))]
    return a[:, keep], text_head, list(df.columns)


def is_mask(col):
    u = np.unique(col)
    return len(u) <= 2 and np.all(np.isin(u, [0.0, 1.0]))


def split_triplet(a, order):
    if order != "auto":
        idx = {c: i for i, c in enumerate(order.split(","))}
        return a[:, idx["trace"]], a[:, idx["mask"]], a[:, idx["clean"]]
    mcols = [j for j in range(3) if is_mask(a[:, j])]
    if len(mcols) != 1:
        raise ValueError(f"could not identify the mask column (0/1 columns: {mcols})")
    others = [j for j in range(3) if j != mcols[0]]
    hi, lo = sorted(others, key=lambda j: -a[:, j].sum())
    return a[:, hi], a[:, mcols[0]], a[:, lo]


def unit_cluster(art, mask, clean):
    cs = np.clip(art - clean, 0, None)
    m = mask > 0.5
    if m.sum() == 0:
        return cs, np.nan, np.nan
    edge = m & ~(np.roll(m, 1) & np.roll(m, -1))
    s = np.median(cs[edge]) / MASK_THRESHOLD
    if not np.isfinite(s) or s <= 0:
        return cs, np.nan, np.nan
    u = cs / s
    pred = u > MASK_THRESHOLD
    return u, s, (pred & m).sum() / max((pred | m).sum(), 1)


# ── inspect ───────────────────────────────────────────────────────────────

def inspect(srcs, a):
    print("CSV files per input and split:")
    per = {}
    for name, sp, _ in srcs:
        key = (name.split("::")[0], sp)
        per[key] = per.get(key, 0) + 1
    for (inp, sp), n in sorted(per.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        print(f"  {inp}: split={sp}  {n} csv")
    missing = [s for s in SPLITS if not any(sp == s for _, sp, _ in srcs)]
    if any(sp is None for _, sp, _ in srcs):
        print("  !! some CSVs have no split -> use --train/--val/--test (or --random-split)")
    if missing:
        print(f"  !! no CSVs for split(s): {missing}")

    name, sp, rd = srcs[0]
    arr, head, cols = read_csv(rd(), a.header)
    print(f"\n== first file: {name}\n-- first {a.header} lines --\n{head}\n-- columns (first 8): {cols[:8]}")
    print(f"numeric block (time, columns): {arr.shape}   split={sp}   D={find_D(name, head, a.d_default)}")
    stats = []
    for k in range(min(arr.shape[1] // a.col_per_example, 40)):
        blk = arr[:, k * 3:(k + 1) * 3]
        try:
            art, m, clean = split_triplet(blk, a.order)
        except ValueError as e:
            print(f"example {k}: {e}; column means {blk.mean(0)}")
            continue
        _, s, iou = unit_cluster(art, m, clean)
        stats.append((clean.mean(), clean.std(), (art - clean).max(), m.mean(), s, iou,
                      (art - clean)[m < 0.5].mean() / clean.mean(),
                      float(np.mean(art - clean >= -1e-6 * max(art.max(), 1)))))
    if not stats:
        raise SystemExit("no triplet parsed; check --header / --order")
    S = np.array(stats, float)
    names = ["clean mean", "clean std", "peak (trace-clean) max", "mask frac", "scale est",
             "IoU(unit>0.04, mask)", "artifact outside mask / clean mean", "frac trace>=clean"]
    print(f"\nper-example diagnostics over {len(S)} examples (median [min, max]):")
    for j, n in enumerate(names):
        col = S[:, j][np.isfinite(S[:, j])]
        if len(col):
            print(f"  {n:38s} {np.median(col):10.4g}  [{col.min():.4g}, {col.max():.4g}]")
    r = np.nanmedian(S[:, 6])
    print("\nchecks:")
    print("  additivity (frac trace>=clean ~ 1)  ->", "OK" if np.nanmedian(S[:, 7]) > 0.99 else "FAILS: trace is not clean + cluster")
    print("  scale recovery (IoU ~ 1)            ->", "OK" if np.nanmedian(S[:, 5]) > 0.9 else "POOR: mask is not cluster > 0.04*scale")
    print(f"  scale (paper: 5000-10000)           -> {np.nanmedian(S[:, 4]):.0f}")
    print(f"  artifact left outside the mask = {r:.2f} x clean mean "
          f"({'Seltmann labels under-segment for downstream FCS -> tier 3 (physical labels) is the main result' if r > 0.1 else 'Seltmann labels are downstream-valid'})")


# ── build ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="*", help="ZIP archives / folders / CSVs (split from names)")
    for sp in SPLITS:
        ap.add_argument(f"--{sp}", nargs="+", help=f"inputs that are the {sp} split")
    ap.add_argument("--out", default="data/bank_zenodo.npz")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--header", type=int, default=12)
    ap.add_argument("--col-per-example", type=int, default=3)
    ap.add_argument("--order", default="auto", help="column order in a triplet, e.g. trace,mask,clean")
    ap.add_argument("--d-default", type=float, default=None)
    ap.add_argument("--random-split", action="store_true", help="allow 67/11/22 split for CSVs without one")
    ap.add_argument("--max-per-group", type=int, default=0, help="cap molecule traces per D group and split")
    ap.add_argument("--heldout-n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    srcs = collect(a)
    print(f"{len(srcs)} CSV files found")
    if a.inspect:
        inspect(srcs, a)
        return
    if any(sp is None for _, sp, _ in srcs) and not a.random_split:
        bad = sorted({n.split("::")[0] for n, sp, _ in srcs if sp is None})
        raise SystemExit(f"no split for CSVs in {bad}: pass them via --train/--val/--test, or --random-split")

    rng = np.random.default_rng(a.seed)
    mol, clus = {}, {sp: [] for sp in SPLITS}
    scales, ious, T, n_bad, per_file = [], [], None, 0, {sp: 0 for sp in SPLITS}
    for i, (name, sp_file, rd) in enumerate(srcs):
        arr, head, _ = read_csv(rd(), a.header)
        D = find_D(name, head, a.d_default)
        T = arr.shape[0] if T is None else min(T, arr.shape[0])
        for k in range(arr.shape[1] // a.col_per_example):
            try:
                art, m, clean = split_triplet(arr[:, k * 3:(k + 1) * 3], a.order)
            except ValueError:
                n_bad += 1
                continue
            sp = sp_file or str(rng.choice(SPLITS, p=[0.67, 0.11, 0.22]))
            u, s, iou = unit_cluster(art, m, clean)
            if not a.max_per_group or len(mol.get((D, sp), [])) < a.max_per_group:
                mol.setdefault((D, sp), []).append(clean.astype(np.float32))
            clus[sp].append((u.astype(np.float32), s))
            per_file[sp] += 1
            if np.isfinite(s):
                scales.append(s); ious.append(iou)
        if i % 10 == 0 or i == len(srcs) - 1:
            print(f"  {i + 1}/{len(srcs)} files, examples per split {per_file}", flush=True)

    s_med = float(np.median(scales)) if scales else 7500.0
    out, Ds = {}, sorted({d for d, _ in mol})
    out["D_mol"] = np.array(Ds)
    out["source"] = np.array("zenodo")
    for g, D in enumerate(Ds):
        parts, n0 = [], 0
        for sp in SPLITS:
            L = mol.get((D, sp), [])
            if not L:
                print(f"WARNING: D={D} has no {sp} traces (that D is then never drawn for {sp})")
            parts += [x[:T] for x in L]
            out[f"split_mol_g{g}_{sp}"] = np.arange(n0, n0 + len(L)); n0 += len(L)
        out[f"mol_g{g}"] = np.stack(parts)
    cl, n0 = [], 0
    for sp in SPLITS:
        for u, s in clus[sp]:
            cl.append((u if np.isfinite(s) else u / s_med)[:T])   # no mask: scale from the median
        out[f"split_clu_zen_{sp}"] = np.arange(n0, n0 + len(clus[sp])); n0 += len(clus[sp])
    out["clu_zen"] = np.stack(cl)
    if a.heldout_n:
        for gname in HELDOUT_CLUSTER_GROUPS:
            out[f"clu_{gname}"] = np.stack([simulate_cluster_trace(gname, rng, T) for _ in range(a.heldout_n)])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"\nwrote {a.out}: T={T}, D groups={Ds}")
    for g, D in enumerate(Ds):
        print(f"  D={D}: " + " ".join(f"{sp}={len(out[f'split_mol_g{g}_{sp}'])}" for sp in SPLITS))
    print("  clusters: " + " ".join(f"{sp}={len(clus[sp])}" for sp in SPLITS) +
          f"; scale median {s_med:.0f}; IoU median {np.median(ious) if ious else float('nan'):.3f}; "
          f"unparsed triplets {n_bad}; held-out simulated groups: "
          f"{list(HELDOUT_CLUSTER_GROUPS) if a.heldout_n else 'none'}")


if __name__ == "__main__":
    main()
