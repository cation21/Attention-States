"""Hand-crafted per-window features: baselines and the aperiodic analysis. CPU only.

    python -m attn.features            # -> processed/features.parquet (run once, after preprocessing)

Per window:
  aperiodic exponent/offset and alpha peak power (specparam on the channel-averaged spectrum)
  periodic band power per region (spectrum minus aperiodic fit)   -> "periodic-feature baseline"
  raw log band power per region                                   -> raw-PSD baseline
  posterior raw alpha power                                       -> "alpha power alone"
  heart: mean/SD of IBI, RMSSD-like successive difference         -> heart-only baseline
  gaze: pupil mean/SD, gaze dispersion, velocity, valid fraction  -> gaze-only baseline
Spectra use the raw microvolt EEG, not the per-recording scaled copy the encoder sees.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import welch

from attn.common import cfg, montage, processed_dir
from attn.windows import window_table

BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
FIT_RANGE = (2.0, 40.0)


def region_of(ch: str) -> str:
    c = ch.upper()
    if c.startswith(("FT", "T", "TP")):
        return "temporal"
    if c.startswith(("FP", "AF", "F")) and not c.startswith("FC"):
        return "frontal"
    if c.startswith(("FC", "C", "CP")):
        return "central"
    if c.startswith(("PO", "P")):
        return "parietal"
    return "occipital"   # O*, Iz


def fit_aperiodic(freqs: np.ndarray, psd: np.ndarray) -> tuple[float, float, float]:
    """(offset, exponent, alpha peak power above aperiodic) with specparam, robust fallback."""
    try:
        from specparam import SpectralModel
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fm = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=4, aperiodic_mode="fixed", verbose=False)
            fm.fit(freqs, psd, list(FIT_RANGE))
            off, exp = fm.get_params("aperiodic")[:2] if hasattr(fm, "get_params") else fm.aperiodic_params_[:2]
    except Exception:  # noqa: BLE001 - fall back to a log-log line outside the alpha band
        sel = (freqs >= FIT_RANGE[0]) & (freqs <= FIT_RANGE[1]) & ((freqs < 7) | (freqs > 14))
        slope, off = np.polyfit(np.log10(freqs[sel]), np.log10(psd[sel]), 1)
        exp = -slope
    flat = np.log10(psd) - (off - exp * np.log10(freqs))
    a = (freqs >= 8) & (freqs <= 13)
    return float(off), float(exp), float(flat[a].max())


def spectral_features(x: np.ndarray, fs: float, regions: np.ndarray) -> dict:
    """x: [C, T] uV for one window."""
    freqs, psd = welch(x, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), axis=-1)
    keep = (freqs >= 1) & (freqs <= 45)
    freqs, psd = freqs[keep], np.maximum(psd[:, keep], 1e-12)
    out = {}
    off, exp, alpha_peak = fit_aperiodic(freqs, psd.mean(0))
    out.update(aperiodic_offset=off, aperiodic_exponent=exp, alpha_peak_power=alpha_peak)
    for reg in np.unique(regions):
        p = psd[regions == reg].mean(0)
        sel = (freqs >= FIT_RANGE[0]) & (freqs <= FIT_RANGE[1]) & ((freqs < 7) | (freqs > 14))
        slope, intercept = np.polyfit(np.log10(freqs[sel]), np.log10(p[sel]), 1)
        flat = np.log10(p) - (intercept + slope * np.log10(freqs))
        for band, (lo, hi) in BANDS.items():
            b = (freqs >= lo) & (freqs < hi)
            out[f"per_{reg}_{band}"] = float(flat[b].mean())
            out[f"raw_{reg}_{band}"] = float(np.log10(p[b].mean()))
    post = np.isin(regions, ["parietal", "occipital"])
    a = (freqs >= 8) & (freqs < 13)
    out["alpha_posterior"] = float(np.log10(psd[post][:, a].mean()))
    return out


def heart_features(ibi: np.ndarray, valid: np.ndarray) -> dict:
    v = valid.astype(bool)
    if v.mean() < 0.5:
        return {"hr_mean_ibi": np.nan, "hr_sd_ibi": np.nan, "hr_succ_diff": np.nan}
    x = ibi[v]
    return {"hr_mean_ibi": float(x.mean()), "hr_sd_ibi": float(x.std()),
            "hr_succ_diff": float(np.sqrt(np.mean(np.diff(x) ** 2))) if len(x) > 1 else np.nan}


def gaze_features(g: np.ndarray, fs: float) -> dict:
    pupil, x, y, valid = g
    ok = valid > 0.5
    if ok.mean() < 0.3:
        return {k: np.nan for k in ["gz_pupil_mean", "gz_pupil_sd", "gz_x_sd", "gz_y_sd", "gz_velocity", "gz_valid"]}
    vel = np.hypot(np.diff(x[ok]), np.diff(y[ok])) * fs
    return {"gz_pupil_mean": float(pupil[ok].mean()), "gz_pupil_sd": float(pupil[ok].std()),
            "gz_x_sd": float(x[ok].std()), "gz_y_sd": float(y[ok].std()),
            "gz_velocity": float(np.median(vel)) if len(vel) else np.nan, "gz_valid": float(valid.mean())}


def main() -> int:
    c = cfg()
    root = processed_dir()
    recs = pd.read_parquet(root / "recordings.parquet")
    win = window_table(recs, pd.read_parquet(root / "segments.parquet"))
    fs, bfs, gfs, L = c["eeg"]["fs"], c["body"]["fs"], c["body"]["gaze_fs"], c["windows"]["length"]
    regions = np.array([region_of(ch) for ch in montage()])
    rows = []
    for rid, w in win.groupby("rec_id", sort=False):
        z = np.load(root / "recordings" / f"{rid}.npz")
        eeg = z["eeg"].astype(np.float32)
        for t in w["start"]:
            a = int(round(t * fs))
            seg = eeg[:, a: a + int(L * fs)]
            if seg.shape[1] < int(L * fs):
                continue
            r = {"rec_id": rid, "start": float(t), **spectral_features(seg, fs, regions)}
            if "ibi" in z.files:
                b = int(round(t * bfs))
                r.update(heart_features(z["ibi"][b: b + int(L * bfs)], z["ibi_valid"][b: b + int(L * bfs)]))
            if "gaze" in z.files:
                g = int(round(t * gfs))
                r.update(gaze_features(z["gaze"][:, g: g + int(L * gfs)], gfs))
            rows.append(r)
        print(f"  {rid}: {len(w)} windows", flush=True)
    pd.DataFrame(rows).to_parquet(root / "features.parquet", index=False)
    print(f"features for {len(rows)} windows -> {root / 'features.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
