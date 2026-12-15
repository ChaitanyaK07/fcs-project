"""
Artifact composition and the attacker's catalogue.

Every artifact is a *physical* operation on a simulated trace:

    x = nuisance( mol + scale * sum_g clust_g )
    y = 1[ unscaled cluster intensity > 0.04 ]  (zeroed where the detector drops out)

A Template is a box in this parameter space; sampling a template draws one
concrete artifact. The catalogue is the attacker's finite action set.
Held-out templates use cluster physics and nuisance levels that never appear
in training or in the catalogue.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .sim import MASK_THRESHOLD

BASE_GROUPS = ("c1", "c01", "c001")


@dataclass(frozen=True)
class Template:
    name: str
    groups: Tuple[str, ...] = BASE_GROUPS      # one group drawn per sample (unless multi)
    log10_scale: Tuple[float, float] = (np.log10(5000), np.log10(10000))
    multi: bool = False                        # superpose two different groups
    eta: Optional[Tuple[float, float]] = None  # photons per intensity unit per ms; None = no shot noise
    bleach: Tuple[float, float] = (0.0, 0.0)   # x *= exp(-k t/T)
    dropout: Tuple[int, int] = (0, 0)          # number of zeroed segments (50-500 ms)
    cost: float = 0.0                          # plausibility cost c_pl (attacker pays this)
    relative: bool = False                     # scale in units calibrated to the bank's noise level

    def key(self):
        return json.dumps(asdict(self), sort_keys=True)


SELTMANN = [Template(f"base_{g}", groups=(g,)) for g in BASE_GROUPS]

CATALOGUE: List[Template] = SELTMANN + [
    Template("dim", log10_scale=(np.log10(300), np.log10(1500)), cost=0.02, relative=True),
    Template("vdim", log10_scale=(2.0, np.log10(300)), cost=0.10, relative=True),
    Template("bright", log10_scale=(np.log10(2e4), np.log10(5e4)), cost=0.01, relative=True),
    Template("multi", multi=True, cost=0.01),
    Template("shot", eta=(0.2, 0.5), cost=0.02),
    Template("bleach", bleach=(0.5, 2.0), cost=0.01),
    Template("dropout", dropout=(1, 4), cost=0.01),
    Template("dim_shot", log10_scale=(np.log10(300), np.log10(1500)), eta=(0.2, 0.5), cost=0.05, relative=True),
    Template("dim_bleach", log10_scale=(np.log10(300), np.log10(1500)), bleach=(0.5, 2.0), cost=0.04, relative=True),
]

HELDOUT: List[Template] = [
    Template("ho_c3", groups=("c3",)),
    Template("ho_c0003", groups=("c0003",)),
    Template("ho_c3_dim", groups=("c3",), log10_scale=(np.log10(300), np.log10(1500)), relative=True),
    Template("ho_shot_extreme", eta=(0.05, 0.1)),
    Template("ho_bleach_strong_dim", log10_scale=(np.log10(300), np.log10(1500)), bleach=(3.0, 4.0), relative=True),
    Template("ho_dropout_many_shot", dropout=(6, 10), eta=(0.2, 0.5)),
]


def catalogue_hash(cat: Sequence[Template]) -> str:
    return hashlib.sha1("|".join(t.key() for t in cat).encode()).hexdigest()[:10]


# ── continuous parameterisation for the QPSO oracle ───────────────────────
# p in [-1, 1]^5 -> (group, log10 scale, log10 eta or none, bleach k, dropout n)
P_DIM = 5


def template_from_point(p: np.ndarray, name: str = "qpso") -> Template:
    p = np.clip(np.asarray(p, float), -1, 1)
    g = BASE_GROUPS[min(int((p[0] + 1) / 2 * 3), 2)]
    ls = 2.0 + (p[1] + 1) / 2 * (np.log10(5e4) - 2.0)                 # 100 .. 50000
    eta_l = -1.0 + (p[2] + 1) / 2 * 1.5                               # 0.1 .. 3.16 ; >0.3 -> noiseless
    eta = None if eta_l > 0.3 else (10 ** eta_l, 10 ** eta_l)
    bk = (p[3] + 1) / 2 * 2.0
    nd = int(round((p[4] + 1) / 2 * 4))
    return Template(name, groups=(g,), log10_scale=(ls - 0.05, ls + 0.05), eta=eta, relative=True,
                    bleach=(bk, bk), dropout=(nd, nd), cost=plausibility_cost(ls, eta, bk, nd))


def plausibility_cost(log10_scale, eta, bleach_k, n_drop) -> float:
    """Same units as the catalogue costs. Dimmer, noisier, more degraded = less plausible."""
    c = 0.0
    if log10_scale < np.log10(5000):
        c += 0.03 * (np.log10(5000) - log10_scale)       # ~0.05 at scale 100
    if eta is not None:
        c += 0.02 + 0.03 * max(0.0, np.log10(0.5 / eta[0]))
    c += 0.005 * bleach_k + 0.003 * n_drop
    return float(c)


# ── composition ───────────────────────────────────────────────────────────
LABEL_MODES = ("seltmann", "physical")
SIM_REF_STD = 2.76    # median molecule-trace std of the Seltmann-faithful simulator (pilot bank)
PHYS_K = 0.5          # physical label: artifact contribution > PHYS_K * molecule-signal noise
VIS_K = 1.0           # detectability: a labelled point is "visible" if contribution > VIS_K * noise


class Bank:
    """Trace bank. Two on-disk formats (both .npz):

    simulated (scripts/make_bank.py): mol (G, K, T), shared split_mol_<split>,
        clu_<group> (n, T) unit-brightness cluster traces, shared split_clu_<split>.
    zenodo (scripts/bank_from_zenodo.py): mol_g<i> (K_i, T) with
        split_mol_g<i>_<split>; clusters pooled in clu_zen with split_clu_zen_<split>
        (the CSVs do not say which cluster group a trace came from, so the three
        base group names alias the same pool); held-out groups simulated.
    """

    def __init__(self, path: str):
        z = np.load(path)
        f = set(z.files)
        self.D_mol = z["D_mol"]
        G = len(self.D_mol)
        self.split = {k[6:]: z[k] for k in f if k.startswith("split_")}
        if "mol" in f:
            m = z["mol"]
            self.mol = [m[g] for g in range(G)]
            self._mi = {sp: [self.split[f"mol_{sp}"]] * G for sp in ("train", "val", "test")}
        else:
            self.mol = [z[f"mol_g{g}"] for g in range(G)]
            self._mi = {sp: [self.split[f"mol_g{g}_{sp}"] for g in range(G)]
                        for sp in ("train", "val", "test")}
        self.clu = {k[4:]: z[k] for k in f if k.startswith("clu_")}
        if "zen" in self.clu:
            for g in BASE_GROUPS:
                self.clu.setdefault(g, self.clu["zen"])
                for sp in ("train", "val", "test"):
                    self.split.setdefault(f"clu_{g}_{sp}", self.split[f"clu_zen_{sp}"])
        self.T = self.mol[0].shape[-1]
        self.mol_std = [m.std(-1) for m in self.mol]
        self.mol_mean = [m.mean(-1) for m in self.mol]
        # Relative templates (dim, vdim, bright, oracle points) are defined at the
        # simulator's noise level. scale_ref maps them to this bank's units so a
        # "dim" artifact has the same SNR on any dataset. Tier 1 on Zenodo showed
        # why: with absolute scales, dim/vdim were ~75% invisible there.
        self.scale_ref = float(np.median(np.concatenate(self.mol_std)) / SIM_REF_STD)

    def mol_idx(self, split, group=0):
        return self._mi[split][group]

    def clu_idx(self, group, split):
        if f"clu_{group}_{split}" in self.split:
            return self.split[f"clu_{group}_{split}"]
        if group in BASE_GROUPS:
            return self.split[f"clu_{split}"]
        return np.arange(len(self.clu[group]))        # held-out groups: test only


def sample_artifact(bank: Bank, tpl: Template, split: str, rng: np.random.Generator,
                    mol_group: Optional[int] = None, label: str = "seltmann",
                    phys_k: float = PHYS_K, return_art: bool = False):
    """Returns (x_raw, mask, mol_trace, info).

    label="seltmann": mask = unscaled cluster trace > 0.04 (paper definition).
    label="physical": mask = expected artifact contribution > phys_k * sigma_noise,
        sigma_noise = molecule-signal std (+ shot noise). This is the region whose
        removal actually restores tau_D (pilot: 12% vs 82% error with the
        Seltmann mask). info["vis_frac"] = fraction of the Seltmann mask that is
        visible (contribution > VIS_K * sigma_noise) -- the detectability term of
        the attacker's plausibility cost.
    RNG consumption is identical for both label modes (paired test sets).
    return_art=True adds info["art"], the expected artifact contribution on live
    bins (after bleaching and eta scaling), for the downstream payoffs in game.py.
    It does not change RNG consumption.
    """
    T = bank.T
    gi = int(rng.integers(len(bank.D_mol))) if mol_group is None else mol_group
    mi = int(rng.choice(bank.mol_idx(split, gi)))
    mol = bank.mol[gi][mi].astype(np.float64)
    groups = list(tpl.groups)
    if tpl.multi:
        chosen = list(rng.choice(groups, size=2, replace=False))
    else:
        chosen = [groups[int(rng.integers(len(groups)))]]
    clu = np.zeros(T)
    for g in chosen:
        clu += bank.clu[g][int(rng.choice(bank.clu_idx(g, split)))]
    scale = 10 ** rng.uniform(*tpl.log10_scale)
    if tpl.relative:
        scale *= bank.scale_ref
    mask_s = clu > MASK_THRESHOLD
    art = scale * clu                                   # expected artifact contribution
    x = mol + art
    k = rng.uniform(*tpl.bleach)
    if k > 0:
        f = np.exp(-k * np.arange(T) / T)
        x = x * f; art = art * f
    nd = int(rng.integers(tpl.dropout[0], tpl.dropout[1] + 1))
    alive = np.ones(T, bool)
    for _ in range(nd):
        L = int(rng.integers(50, 501)); s = int(rng.integers(0, T - L))
        x[s:s + L] = 0.0
        alive[s:s + L] = False
    sig = float(bank.mol_std[gi][mi])
    if tpl.eta is not None:
        eta = rng.uniform(*tpl.eta)
        x = rng.poisson(eta * x).astype(np.float64)
        art = art * eta
        sig = float(np.sqrt((eta * sig) ** 2 + eta * bank.mol_mean[gi][mi]))
    mask_s &= alive
    mask_p = (art > phys_k * sig) & alive
    ns = int(mask_s.sum())
    vis = float((mask_s & (art > VIS_K * sig)).sum() / ns) if ns else 1.0
    mask = (mask_p if label == "physical" else mask_s).astype(np.float32)
    info = dict(D_mol=float(bank.D_mol[gi]), mol_group=gi, mol_idx=mi, scale=scale,
                groups=chosen, bleach=k, n_drop=nd, template=tpl.name, vis_frac=vis)
    if return_art:
        info["art"] = (art * alive).astype(np.float32)
    return x.astype(np.float32), mask, bank.mol[gi][mi], info


def robust_scale(x: np.ndarray) -> np.ndarray:
    """Per-trace sklearn-RobustScaler equivalent (Seltmann's scaler='robust')."""
    med = np.median(x, axis=-1, keepdims=True)
    q75, q25 = np.percentile(x, [75, 25], axis=-1, keepdims=True)
    iqr = np.where(q75 - q25 < 1e-6, 1.0, q75 - q25)
    return ((x - med) / iqr).astype(np.float32)


def sample_item(bank, tpl, split, rng, crop=None, label="seltmann"):
    x, m, _, info = sample_artifact(bank, tpl, split, rng, label=label)
    x = robust_scale(x)
    if crop is not None and crop < len(x):
        s = int(rng.integers(0, len(x) - crop + 1))
        x, m = x[s:s + crop], m[s:s + crop]
    return x, m, info["vis_frac"]


def make_batch(bank, templates, weights, split, rng, B, crop=None, label="seltmann",
               return_vis=False):
    """Draw a batch; template per item ~ weights. Returns x (B,1,L), y (B,1,L), template ids."""
    weights = np.asarray(weights, float); weights = weights / weights.sum()
    ids = rng.choice(len(templates), size=B, p=weights)
    xs, ys, vs = [], [], []
    for j in ids:
        x, m, v = sample_item(bank, templates[j], split, rng, crop, label)
        xs.append(x); ys.append(m); vs.append(v)
    out = (np.stack(xs)[:, None], np.stack(ys)[:, None], ids)
    return out + (np.array(vs),) if return_vis else out


def make_eval_set(bank, tpl, split, n, seed, keep_raw=False, label="seltmann"):
    rng = np.random.default_rng(seed)
    X, Y, M, infos, R = [], [], [], [], []
    for i in range(n):
        x, m, mol, info = sample_artifact(bank, tpl, split, rng, mol_group=i % len(bank.D_mol),
                                          label=label)
        X.append(robust_scale(x)); Y.append(m); infos.append(info)
        if keep_raw:
            R.append(x); M.append(mol)
    out = dict(x=np.stack(X)[:, None], y=np.stack(Y)[:, None], info=infos)
    if keep_raw:
        out["raw"] = np.stack(R); out["mol"] = np.stack(M)
    return out
