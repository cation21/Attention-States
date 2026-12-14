"""ds001787: meditation with experience-sampling probes about every 2 min (Brandmeyer & Delorme 2016).

Each probe (EEG trigger 128) asks three questions in order (code/run_mw_experiment6.m):
  1 depth of meditation, 2 mind wandering, 3 tiredness; each answered with key 0-3.
The EEG triggers for answers are 2**key, so key 0 sends value 1, which is not in the event
files: the ratings must come from the behavioural text files in code/MW_Current_TextFileBIDS.zip.
Text-file names do not map cleanly onto BIDS sessions, so each session is matched to the text
file whose probe times line up best with its 128 triggers.

Body signals are present in the BDF files (Plet = PPG, GSR1, Resp); PPG is turned into the
same IBI series as the other datasets so cardiac zero-shot checks are possible.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from attn.common import cfg, raw_dir
from attn.datasets import Recording
from attn.preprocess import eeg_from_raw, ibi_series, slow_series

ROOT_NAME = "ds001787"
PROBE_CODE = 128
_Q = re.compile(r"MW question asked at time\s+([\d.]+)")
_K = re.compile(r"Key (\d) \(code \d\) pressed at time\s+([\d.]+) seconds, status (\d)")


def parse_behaviour(text: str) -> pd.DataFrame:
    """Text log -> one row per probe: t (script clock), depth, mw, tired (NaN if unanswered)."""
    rows = []
    for line in text.splitlines():
        if m := _Q.search(line):
            rows.append({"t": float(m.group(1)), "depth": np.nan, "mw": np.nan, "tired": np.nan})
        elif (m := _K.search(line)) and rows:
            key, status = int(m.group(1)), int(m.group(3))
            field = {1: "depth", 2: "mw", 3: "tired"}.get(status)
            if field and np.isnan(rows[-1][field]):
                rows[-1][field] = key
    return pd.DataFrame(rows, columns=["t", "depth", "mw", "tired"])


def match_probes(eeg_t: np.ndarray, beh_t: np.ndarray, tol: float = 2.0) -> tuple[np.ndarray, int]:
    """Find the clock offset aligning behaviour probe times to EEG probe times.

    Returns (index into eeg_t for each behaviour probe or -1, number matched).
    """
    best = (np.full(len(beh_t), -1), 0)
    for off in {round(e - b, 1) for e in eeg_t for b in beh_t}:
        pred = beh_t + off
        j = np.clip(np.searchsorted(eeg_t, pred), 1, max(len(eeg_t) - 1, 1))
        cand = np.stack([j - 1, j]) if len(eeg_t) > 1 else np.zeros((2, len(pred)), int)
        d = np.abs(eeg_t[cand] - pred)
        pick = cand[d.argmin(0), np.arange(len(pred))]
        idx = np.where(d.min(0) < tol, pick, -1)
        n = int((idx >= 0).sum())
        if n > best[1]:
            best = (idx, n)
    return best


def _behaviour_files(root: Path) -> dict[int, dict[str, str]]:
    """Subject number -> {file name: text}, from the zip in code/."""
    out: dict[int, dict[str, str]] = {}
    zp = root / "code" / "MW_Current_TextFileBIDS.zip"
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():
            base = name.split("/")[-1]
            m = re.match(r"sub(\d+)_.*info\.txt$", base)
            if m and not name.startswith("__MACOSX"):
                out.setdefault(int(m.group(1)), {})[base] = z.read(name).decode("utf-8", "replace")
    return out


def probe_segments(probes_eeg: np.ndarray, ratings: pd.DataFrame, idx: np.ndarray) -> list[dict]:
    c = cfg()["meditation"]
    segs = []
    for row, j in zip(ratings.itertuples(), idx):
        if j < 0:
            continue
        p = float(probes_eeg[j])
        end = p - c["probe_gap"]
        start = end - c["pre_probe"]
        if start < 0:
            continue
        segs.append({"start": start, "end": end, "label": "probe", "probe_time": p,
                     "depth": row.depth, "mw": row.mw, "tired": row.tired})
    return segs


def load_all(subjects: list[str] | None = None) -> Iterator[Recording]:
    import mne
    root = raw_dir() / ROOT_NAME
    chan_names = pd.read_csv(root / "task-meditation_channels.tsv", sep="\t")["name"].tolist()
    parts = pd.read_csv(root / "participants.tsv", sep="\t")
    beh = _behaviour_files(root)
    for _, prow in parts.iterrows():
        sub = prow["participant_id"]
        if subjects and sub not in subjects:
            continue
        for bdf in sorted((root / sub).glob("ses-*/eeg/*_eeg.bdf")):
            ses = bdf.parts[-3].replace("ses-", "")
            raw = mne.io.read_raw_bdf(bdf, preload=True, verbose="error")
            if raw.ch_names[: len(chan_names)] != chan_names and len(raw.ch_names) >= len(chan_names):
                raw.rename_channels(dict(zip(raw.ch_names[: len(chan_names)], chan_names)))
            fs, dur = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
            ev = pd.read_csv(str(bdf).replace("_eeg.bdf", "_events.tsv"), sep="\t")
            probes = np.sort(ev.loc[ev["value"] == PROBE_CODE, "onset"].to_numpy(float))
            # choose the behaviour file that lines up best with this session's probes
            best = (None, None, 0, "")
            for fname, text in beh.get(int(sub.split("-")[1]), {}).items():
                r = parse_behaviour(text)
                if len(r) and len(probes):
                    idx, n = match_probes(probes, r["t"].to_numpy())
                    if n > best[2]:
                        best = (r, idx, n, fname)
            ratings, idx, n, fname = best
            if ratings is None or n < 0.5 * len(probes):
                print(f"  {sub} ses-{ses}: behaviour match too weak ({n}/{len(probes)}), no ratings")
                segs = []
            else:
                segs = probe_segments(probes, ratings, idx)
            ibi = ibi_valid = gsr = None
            if "Plet" in raw.ch_names:
                ibi, ibi_valid = ibi_series(raw.get_data(picks=["Plet"])[0], fs, "ppg", dur)
            if "GSR1" in raw.ch_names:
                gsr = slow_series(raw.get_data(picks=["GSR1"])[0], fs, dur)
            yield Recording(
                rec_id=f"meditation_{sub}_{ses}", dataset="meditation", subject=sub, session=ses,
                task="meditation", group=f"meditation_{sub}_{ses}", eeg=eeg_from_raw(raw),
                segments=segs, ibi=ibi, ibi_valid=ibi_valid, gsr=gsr,
                meta={"group": prow.get("group"), "behaviour_file": fname,
                      "probes_eeg": int(len(probes)), "probes_matched": int(n)},
            )
