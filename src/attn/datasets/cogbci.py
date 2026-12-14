"""COG-BCI (Zenodo 7413650, v4): 29 people x 3 sessions one week apart. EEGLAB files per task.

We use N-back (0/1/2-back) and the four resting-state files. ECG is channel ECG1.
N-back blocks are cut from the block start/end triggers in triggerlist.txt; resting files
are used whole. Run scripts/extract_cogbci.py first to unpack only these files.
"""
from __future__ import annotations

import re
from typing import Iterator

import numpy as np

from attn.common import cfg, raw_dir
from attn.datasets import Recording
from attn.preprocess import eeg_from_raw, ibi_series

ROOT_NAME = "cogbci"
BLOCK_CODES = {  # task file -> (block start, block end)
    "zeroBACK": ("6011", "6012"),
    "oneBACK": ("6111", "6112"),
    "twoBACK": ("6211", "6212"),
}
ECG_NAMES = ("ECG1", "ECG")


def block_segments(onsets: np.ndarray, codes: list[str], task: str, duration: float) -> list[dict]:
    """Pair each block-start trigger with the next block-end trigger. Resting: whole file."""
    if task not in BLOCK_CODES:
        return [{"start": 0.0, "end": duration, "label": task}]
    start_c, end_c = BLOCK_CODES[task]
    segs, open_t = [], None
    for t, c in sorted(zip(onsets, codes)):
        if c == start_c:
            open_t = t
        elif c == end_c and open_t is not None:
            segs.append({"start": float(open_t), "end": float(t), "label": task})
            open_t = None
    if not segs:  # no block markers: fall back to the whole file and say so
        print(f"    no block markers in {task}; using whole file")
        segs = [{"start": 0.0, "end": duration, "label": task}]
    return segs


def load_all(subjects: list[int] | None = None) -> Iterator[Recording]:
    import mne
    c = cfg()["cogbci"]
    root = raw_dir() / ROOT_NAME
    for s in subjects or c["subjects"]:
        sub = f"sub-{s:02d}"
        for ses_dir in sorted((root / sub).glob("ses-S*")):
            ses = ses_dir.name.replace("ses-", "")
            for task in c["tasks"]:
                path = ses_dir / "eeg" / f"{task}.set"
                if not path.exists():
                    print(f"  missing {path}")
                    continue
                raw = mne.io.read_raw_eeglab(path, preload=True, verbose="error")
                fs, dur = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
                codes = [re.sub(r"\D", "", str(d)) for d in raw.annotations.description]
                segs = block_segments(np.asarray(raw.annotations.onset), codes, task, dur)
                ibi = ibi_valid = None
                ecg = next((ch for ch in ECG_NAMES if ch in raw.ch_names), None)
                if ecg:
                    ibi, ibi_valid = ibi_series(raw.get_data(picks=[ecg])[0], fs, "ecg", dur)
                yield Recording(
                    rec_id=f"cogbci_{sub}_{ses}_{task}", dataset="cogbci", subject=sub, session=ses,
                    task=task, group=f"cogbci_{sub}_{ses}", eeg=eeg_from_raw(raw), segments=segs,
                    ibi=ibi, ibi_valid=ibi_valid,
                )
