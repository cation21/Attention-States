"""Signal preprocessing shared by every dataset loader.

EEG: canonical montage -> 1-45 Hz band-pass -> 256 Hz -> average reference (over the montage).
Cardiac: ECG R-peaks or PPG pulse peaks -> cleaned inter-beat intervals -> 4 Hz series.
GSR / gaze: low-pass + resample onto the same time base.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from attn.common import cfg, montage


def eeg_from_raw(raw, rename: dict[str, str] | None = None) -> np.ndarray:
    """MNE Raw -> float32 [n_montage, T] in microvolts at cfg fs. Missing channels raise."""
    c = cfg()["eeg"]
    raw = raw.copy()
    if rename:
        raw.rename_channels({k: v for k, v in rename.items() if k in raw.ch_names})
    chans = montage()
    lower = {ch.lower(): ch for ch in raw.ch_names}
    missing = [ch for ch in chans if ch.lower() not in lower]
    if missing:
        raise ValueError(f"montage channels missing: {missing}")
    raw.pick([lower[ch.lower()] for ch in chans])
    raw.load_data()
    raw.set_channel_types({ch: "eeg" for ch in raw.ch_names}, on_unit_change="ignore")
    raw.filter(c["l_freq"], c["h_freq"], picks="all", verbose="error")
    if abs(raw.info["sfreq"] - c["fs"]) > 1e-6:
        raw.resample(c["fs"], verbose="error")
    x = raw.get_data(picks="all") * 1e6            # V -> uV
    x -= x.mean(axis=0, keepdims=True)             # average reference over the montage only
    return x.astype(np.float32)


def _clean_ibi(beat_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Beat times (s) -> (interval midpoint times, intervals) with implausible beats removed."""
    b = cfg()["body"]
    if len(beat_times) < 3:
        return np.empty(0), np.empty(0)
    ibi = np.diff(beat_times)
    t = beat_times[1:]
    ok = (ibi >= b["ibi_min"]) & (ibi <= b["ibi_max"])
    med = np.median(ibi[ok]) if ok.any() else np.median(ibi)
    # successive-difference rule against a running median, robust to single missed beats
    ok &= np.abs(ibi - med) / med < max(b["ibi_max_jump"] * 2, 0.5)
    prev = np.r_[ibi[0], ibi[:-1]]
    ok &= np.abs(ibi - prev) / prev < b["ibi_max_jump"] * 2
    return t[ok], ibi[ok]


def ibi_series(signal: np.ndarray, fs: float, kind: str, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """ECG or PPG -> (ibi_4hz [T4] in seconds, valid_4hz [T4] 0/1). Same output for both sensors."""
    import neurokit2 as nk
    body_fs = cfg()["body"]["fs"]
    sig = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    if kind == "ecg":
        clean = nk.ecg_clean(sig, sampling_rate=int(round(fs)))
        _, info = nk.ecg_peaks(clean, sampling_rate=int(round(fs)), correct_artifacts=True)
        peaks = info["ECG_R_Peaks"]
    elif kind == "ppg":
        clean = nk.ppg_clean(sig, sampling_rate=int(round(fs)))
        info = nk.ppg_findpeaks(clean, sampling_rate=int(round(fs)))
        peaks = info["PPG_Peaks"]
    else:
        raise ValueError(kind)
    t, ibi = _clean_ibi(np.asarray(peaks) / fs)
    grid = np.arange(int(duration * body_fs)) / body_fs
    if len(t) < 4:
        return np.zeros_like(grid, dtype=np.float32), np.zeros_like(grid, dtype=np.uint8)
    f = interp1d(t, ibi, bounds_error=False, fill_value=(ibi[0], ibi[-1]))
    series = f(grid).astype(np.float32)
    # valid where a clean beat lies within 2.5 s
    idx = np.searchsorted(t, grid)
    dist = np.minimum(np.abs(grid - t[np.clip(idx - 1, 0, len(t) - 1)]),
                      np.abs(grid - t[np.clip(idx, 0, len(t) - 1)]))
    return series, (dist < 2.5).astype(np.uint8)


def slow_series(signal: np.ndarray, fs: float, duration: float, target_fs: float | None = None,
                cutoff: float = 1.0) -> np.ndarray:
    """Low-pass then resample a slow signal (GSR) onto the target time base."""
    target_fs = target_fs or cfg()["body"]["fs"]
    sig = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    sos = butter(2, cutoff, btype="low", fs=fs, output="sos")
    sig = sosfiltfilt(sos, sig)
    n = int(duration * target_fs)
    t_src = np.arange(len(sig)) / fs
    return np.interp(np.arange(n) / target_fs, t_src, sig).astype(np.float32)


def downsample_int(x: np.ndarray, fs: float, target: float) -> np.ndarray:
    from fractions import Fraction
    fr = Fraction(target / fs).limit_denominator(1000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=-1)
