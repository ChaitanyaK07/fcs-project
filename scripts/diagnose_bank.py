"""Per-split diagnostics of a trace bank (CPU, ~1 min).

  python scripts/diagnose_bank.py data/bank_zenodo.npz > bank_diag.txt

Checks whether train / val / test splits differ in molecule-signal level and
noise, and how visible each artifact template is per split. Tier 7 showed the
dim templates ~100% visible on training probes but 5-31% visible on test sets.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
from fcsr.artifacts import CATALOGUE, HELDOUT, Bank, sample_artifact  # noqa: E402


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/bank_zenodo.npz"
    b = Bank(path)
    print(f"bank {path}: T={b.T}, D groups={list(np.round(b.D_mol, 4))}, scale_ref={b.scale_ref:.3f}")
    print("\nmolecule traces per split (median over traces; per D group):")
    print("  D        split  n     mean     std    std/mean")
    for g, D in enumerate(b.D_mol):
        for sp in ("train", "val", "test"):
            idx = b.mol_idx(sp, g)
            if len(idx) == 0:
                print(f"  {D:<8g} {sp:5s}  0")
                continue
            m = np.median(b.mol_mean[g][idx]); s = np.median(b.mol_std[g][idx])
            print(f"  {D:<8g} {sp:5s}  {len(idx):<5d} {m:8.3f} {s:8.3f} {s / max(m, 1e-9):8.3f}")
    print("\ncluster unit traces per split (pooled):")
    for g in sorted(b.clu):
        for sp in ("train", "val", "test"):
            try:
                idx = b.clu_idx(g, sp)
            except KeyError:
                continue
            c = b.clu[g][idx]
            print(f"  {g:6s} {sp:5s} n={len(idx):<5d} max-median {np.median(c.max(1)):.3f}  "
                  f"frac>0.04 {np.mean(c > 0.04):.4f}")
        if g not in ("zen", "c3", "c0003"):
            pass
    print("\nvisible fraction of labelled points, per template and split (40 draws):")
    rng = np.random.default_rng(0)
    print("  template               train    val   test")
    for t in CATALOGUE + HELDOUT:
        row = []
        for sp in ("train", "val", "test"):
            try:
                v = [sample_artifact(b, t, sp, rng)[3]["vis_frac"] for _ in range(40)]
                row.append(f"{np.mean(v):6.2f}")
            except Exception as e:                     # held-out groups exist only for test
                row.append("    --")
        print(f"  {t.name:22s} " + " ".join(row))


if __name__ == "__main__":
    main()
