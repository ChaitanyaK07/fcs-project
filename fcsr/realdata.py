"""
Real-data (AF488 .ptu) helpers, following Seltmann et al.'s applied correction
(fluotracify `correction.correct_experimental_traces_from_ptu_by_unet_prediction`):

  1. bin photon arrival times to 1 ms -> the trace the U-Net was trained on;
  2. predict an artifact mask on the 1 ms trace (threshold 0.5);
  3. bin the same photons finer (default 1 us: AF488 transit times are tens of
     us, unresolvable at 1 ms), repeat the mask onto the fine bins, drop the
     flagged bins and concatenate ("cut and stitch");
  4. multipletau autocorrelation, fit a one-species 2D anomalous-diffusion model
     G = offset + G0 / (1 + (tau/tauD)^alpha)  (as fluotracify's correlate_and_fit),
     D = w0^2 / (4 tauD), w0 = FWHM / sqrt(2 ln 2), FWHM = 250 nm.

Files are read directly from the Zenodo zips (no extraction) with `ptufile`.
"""
from __future__ import annotations

import io
import warnings
import zipfile

import multipletau
import numpy as np
from scipy.optimize import curve_fit

FWHM_NM = 250.0


def list_ptu(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return sorted(n for n in z.namelist() if n.lower().endswith(".ptu"))


def read_ptu_bytes(zip_path, member):
    with zipfile.ZipFile(zip_path) as z:
        return z.read(member)


def photon_times(raw: bytes):
    """Photon macrotimes in seconds (single detection channel), plus header info."""
    import ptufile
    with ptufile.PtuFile(io.BytesIO(raw)) as p:
        rec = p.decode_records()
        res = float(p.global_resolution)
        names = rec.dtype.names
        keep = np.ones(len(rec), bool)
        if "channel" in names:
            keep &= rec["channel"] >= 0
        if "marker" in names:
            keep &= rec["marker"] == 0
        t = rec["time"][keep].astype(np.float64) * res
        ch = rec["channel"][keep] if "channel" in names else np.zeros(keep.sum(), int)
        info = dict(global_resolution=res, n_records=int(len(rec)), n_photons=int(keep.sum()),
                    channels={int(c): int(n) for c, n in zip(*np.unique(ch, return_counts=True))},
                    t3=bool(getattr(p, "is_t3", False)),
                    acquisition_time=float(getattr(p, "acquisition_time", np.nan) or np.nan))
    return t, ch, info


def bin_times(t, bin_s, t_end=None):
    t_end = t.max() if t_end is None else t_end
    n = int(np.floor(t_end / bin_s))
    idx = (t / bin_s).astype(np.int64)
    idx = idx[idx < n]
    return np.bincount(idx, minlength=n).astype(np.float64)


def _g2d_anom(tau, offset, g0, taud, alpha):
    return offset + g0 / (1.0 + (tau / taud) ** alpha)


def correlate_fit(trace, bin_s, tau_min_s=2e-6, tau_max_s=1.0):
    """multipletau ACF of a binned trace + 2D anomalous fit. Returns dict(tauD_ms, D, alpha, ok)."""
    if len(trace) < 64 or trace.sum() <= 0:
        return dict(tauD_ms=np.nan, D_um2_s=np.nan, alpha=np.nan, n_bins=len(trace))
    g = multipletau.autocorrelate(trace, m=16, normalize=True, deltat=bin_s)
    g = g[(g[:, 0] >= tau_min_s) & (g[:, 0] <= min(tau_max_s, 0.1 * len(trace) * bin_s))]
    tau, y = g[:, 0], g[:, 1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p0 = (0.0, max(y[0], 1e-6), 5e-5, 1.0)
            popt, _ = curve_fit(_g2d_anom, tau, y, p0=p0,
                                bounds=([-0.5, 0.0, 1e-7, 0.6], [1.5, 3000.0, 2.0, 2.0]), maxfev=20000)
        taud_s = float(popt[2])
        w0_um = FWHM_NM / 1000.0 / np.sqrt(2 * np.log(2))
        return dict(tauD_ms=taud_s * 1e3, D_um2_s=w0_um ** 2 / (4 * taud_s), alpha=float(popt[3]),
                    n_bins=len(trace))
    except Exception:
        return dict(tauD_ms=np.nan, D_um2_s=np.nan, alpha=np.nan, n_bins=len(trace))


def cut_and_stitch_fine(fine, mask_1ms, bin_s):
    """Drop fine bins inside flagged 1 ms bins and concatenate the rest."""
    rep = int(round(1e-3 / bin_s))
    n = min(len(mask_1ms) * rep, len(fine))
    keep = np.repeat(mask_1ms < 0.5, rep)[:n]
    return fine[:n][keep]
