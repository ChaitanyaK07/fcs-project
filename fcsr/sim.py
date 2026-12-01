"""
Monte Carlo FCS trace simulator, following Seltmann et al. (2024), "Simulation
experiments" section:

  * 16,384 time steps, step 1 ms
  * 2D box 3000 x 3000 nm (periodic), central Gaussian spot FWHM 250 nm
  * molecules: D_mol in {0.069, 0.08, 0.1, 0.2, 0.4, 0.6, 1, 3, 10, 50} um^2/s,
    N uniform in [500, 3500]
  * clusters: 3 groups -> (3 particles, D=1), (7, D=0.1), (10, D=0.01)
  * cluster trace scaled by 5000-10000; mask = unscaled cluster trace > 0.04

The key design change versus nanosimpy's monolithic traces: molecule and
cluster traces are simulated and stored SEPARATELY. Because the detected
intensity is additive, an artifact trace is  mol + scale * clust, so the
attacker in the game can recompose artifacts (scale, cluster group, extra
nuisances) on the fly without re-simulating. Labels stay exact.
"""
from __future__ import annotations

import numpy as np

T_DEFAULT = 16384
BOX_NM = 3000.0
FWHM_NM = 250.0
DT_MS = 1.0
D_MOL = (0.069, 0.08, 0.1, 0.2, 0.4, 0.6, 1.0, 3.0, 10.0, 50.0)   # um^2/s
CLUSTER_GROUPS = {               # name -> (n_particles, D_clust um^2/s)
    "c1": (3, 1.0),
    "c01": (7, 0.1),
    "c001": (10, 0.01),
}
# held-out cluster physics, never in training or the game catalogue
HELDOUT_CLUSTER_GROUPS = {
    "c3": (2, 3.0),              # faster, narrower spikes than anything trained
    "c0003": (12, 0.003),        # slower, broader plateaus
}
MASK_THRESHOLD = 0.04


def tau_d_ms(D_um2_s: float, fwhm_nm: float = FWHM_NM) -> float:
    """Transit time tau_D = w0^2 / (4D), w0 = 1/e^2 radius = FWHM / sqrt(2 ln 2)."""
    w0 = fwhm_nm / np.sqrt(2 * np.log(2))
    D_nm2_ms = D_um2_s * 1e3
    return w0 ** 2 / (4 * D_nm2_ms)


def simulate_intensity(n: int, D_um2_s: float, T: int = T_DEFAULT,
                       rng: np.random.Generator | None = None,
                       fwhm_nm: float = FWHM_NM, chunk: int = 1024) -> np.ndarray:
    """Sum of Gaussian-spot intensities of n Brownian particles (no shot noise)."""
    rng = rng or np.random.default_rng()
    sig = np.sqrt(2.0 * D_um2_s * 1e3 * DT_MS)            # nm per step, per axis
    k = 4.0 * np.log(2.0) / fwhm_nm ** 2
    pos = rng.uniform(0, BOX_NM, (n, 2)).astype(np.float32)
    out = np.empty(T, np.float32)
    half = BOX_NM / 2
    for t0 in range(0, T, chunk):
        m = min(chunk, T - t0)
        steps = rng.standard_normal((m, n, 2), dtype=np.float32)
        steps *= np.float32(sig)
        traj = np.cumsum(steps, axis=0)
        traj += pos[None]                                  # (m, n, 2)
        traj = np.mod(traj, BOX_NM)
        traj -= np.float32(half)
        r2 = np.einsum('mnk,mnk->mn', traj, traj)
        out[t0:t0 + m] = np.exp(np.float32(-k) * r2).sum(-1)
        traj += np.float32(half)
        pos = traj[-1]
    return out


def simulate_molecule_trace(D: float, rng, T=T_DEFAULT):
    n = int(rng.integers(500, 3501))
    return simulate_intensity(n, D, T, rng), n


def simulate_cluster_trace(group: str, rng, T=T_DEFAULT):
    n, D = {**CLUSTER_GROUPS, **HELDOUT_CLUSTER_GROUPS}[group]
    return simulate_intensity(n, D, T, rng)
