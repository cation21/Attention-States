"""ds007537: smartphone use (10 min) then nature video (5 min). EEG + PPG + GSR + Tobii gaze.

Events (README): phone onset S 12 / offset S 13; video onset S 22 / offset S 23.
S 12 and S 22 also repeat every 20 s as sync pulses, so the first one is the onset.
The eye tracker logs the same TTL pulses as 'in' TTL_high events, used to align gaze to EEG.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from attn.common import cfg, raw_dir
from attn.datasets import Recording
from attn.preprocess import eeg_from_raw, ibi_series, slow_series

ROOT_NAME = "ds007537"
SYNC_CODES = {"S 11", "S 12", "S 13", "S 21", "S 22", "S 23"}


def _eeg_events(path: Path) -> pd.DataFrame:
    ev = pd.read_csv(path, sep="\t")
    ev = ev[ev["trial_type"].astype(str).str.startswith("Stimulus/")].copy()
    ev["code"] = ev["trial_type"].str.replace("Stimulus/", "", regex=False).str.strip()
    ev["code"] = ev["code"].str.replace(r"^S\s*", "S ", regex=True)
    return ev.drop_duplicates(subset=["onset", "code"]).sort_values("onset")


def condition_segments(ev: pd.DataFrame) -> list[dict]:
    def first(code):
        s = ev.loc[ev["code"] == code, "onset"]
        return float(s.iloc[0]) if len(s) else None
    segs = []
    for label, on, off in [("phone", "S 12", "S 13"), ("video", "S 22", "S 23")]:
        a, b = first(on), first(off)
        if a is not None and b is not None and b > a:
            segs.append({"start": a, "end": b, "label": label})
    return segs


def align_gaze_clock(et_in_high_us: np.ndarray, eeg_sync_s: np.ndarray) -> tuple[float, float]:
    """Return (slope, intercept) mapping eye-tracker microseconds -> EEG seconds.

    The first eye-tracker pulse is matched to the first EEG sync pulse, then every pulse
    within 0.25 s of its predicted EEG time is used for a linear fit (absorbs clock drift).
    """
    et = np.sort(et_in_high_us) / 1e6
    eeg = np.sort(eeg_sync_s)
    slope, icpt = 1.0, eeg[0] - et[0]
    for _ in range(2):
        pred = slope * et + icpt
        j = np.clip(np.searchsorted(eeg, pred), 1, len(eeg) - 1)
        nearest = np.where(np.abs(eeg[j] - pred) < np.abs(eeg[j - 1] - pred), eeg[j], eeg[j - 1])
        ok = np.abs(nearest - pred) < 0.25
        if ok.sum() >= 3:
            slope, icpt = np.polyfit(et[ok], nearest[ok], 1)
    return float(slope) / 1e6, float(icpt)


def _gaze(beh: Path, sub: str, ev: pd.DataFrame, duration: float) -> np.ndarray | None:
    stem = beh / f"{sub}_task-phoneuse_recording-cyclopean"
    data_p, side_p, ev_p = (Path(f"{stem}_physio.tsv.gz"), Path(f"{stem}_physio.json"),
                            Path(f"{stem}_physioevents.tsv.gz"))
    if not (data_p.exists() and side_p.exists() and ev_p.exists()):
        return None
    cols = json.loads(side_p.read_text())["Columns"]
    with gzip.open(data_p, "rt") as f:
        g = pd.read_csv(f, sep="\t", header=None, names=cols)
    with gzip.open(ev_p, "rt") as f:
        pe = pd.read_csv(f, sep="\t", header=None, names=["onset", "duration", "trial_type", "direction", "value"])
    pulses = pe.loc[(pe["trial_type"] == "TTL_high") & (pe["direction"] == "in"), "onset"].to_numpy(float)
    sync = ev.loc[ev["code"].isin(SYNC_CODES), "onset"].to_numpy(float)
    if len(pulses) < 3 or len(sync) < 3:
        return None
    slope, icpt = align_gaze_clock(pulses, sync)
    t = g["timestamp"].to_numpy(float) * slope + icpt
    valid = (g["gaze_status"].to_numpy() == 0)
    pl, pr = g["pupil_size_left"].to_numpy(float), g["pupil_size_right"].to_numpy(float)
    pupil = np.where((pl > 0) & (pr > 0), (pl + pr) / 2, np.where(pl > 0, pl, pr))
    valid &= pupil > 0
    fs = cfg()["body"]["gaze_fs"]
    grid = np.arange(int(duration * fs)) / fs
    out = np.zeros((4, len(grid)), np.float32)
    if valid.sum() < 10:
        return out
    for k, v in enumerate([pupil, g["x_coordinate"].to_numpy(float), g["y_coordinate"].to_numpy(float)]):
        out[k] = np.interp(grid, t[valid], v[valid])
    # fraction of valid raw samples near each grid point
    out[3] = np.interp(grid, t, valid.astype(float))
    out[:, (grid < t[0]) | (grid > t[-1])] = 0
    return out


def load_all(subjects: list[str] | None = None) -> Iterator[Recording]:
    import mne
    root = raw_dir() / ROOT_NAME
    parts = pd.read_csv(root / "participants.tsv", sep="\t", encoding="utf-8-sig")
    for _, row in parts.iterrows():
        sub = row["participant_id"]
        if subjects and sub not in subjects:
            continue
        vhdr = root / sub / "eeg" / f"{sub}_task-phoneuse_eeg.vhdr"
        if not vhdr.exists():
            print(f"  skip {sub}: no EEG")
            continue
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="error")
        fs, dur = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
        ev = _eeg_events(root / sub / "eeg" / f"{sub}_task-phoneuse_events.tsv")
        ibi = ibi_valid = gsr = None
        if "PPG" in raw.ch_names:
            ibi, ibi_valid = ibi_series(raw.get_data(picks=["PPG"])[0], fs, "ppg", dur)
        if "GSR" in raw.ch_names:
            gsr = slow_series(raw.get_data(picks=["GSR"])[0], fs, dur)
        yield Recording(
            rec_id=f"phone_{sub}", dataset="phone", subject=sub, session="1", task="phoneuse",
            group=f"phone_{sub}", eeg=eeg_from_raw(raw), segments=condition_segments(ev),
            ibi=ibi, ibi_valid=ibi_valid, gsr=gsr, gaze=_gaze(root / sub / "beh", sub, ev, dur),
            meta={"app_type": row.get("app_type"), "age": row.get("age"), "sex": row.get("sex")},
        )
