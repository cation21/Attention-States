"""Windows, splits and batching. Pure numpy/pandas (+ torch for the batch tensors).

All processed recordings are small (<2 GB total), so they are loaded once into memory and
windows are slices. A window is used only if it lies fully inside one segment.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from attn.common import cfg, processed_dir, splits


def window_table(recordings: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """One row per window: rec_id, start (s), segment label and any segment fields (ratings)."""
    w = cfg()["windows"]
    rows = []
    for seg in segments.itertuples(index=False):
        s = seg._asdict()
        starts = np.arange(s["start"], s["end"] - w["length"] + 1e-9, w["stride"])
        for t in starts:
            rows.append({**s, "start": float(t), "seg_start": s["start"], "seg_end": s["end"]})
    win = pd.DataFrame(rows)
    if win.empty:
        return win
    keep = ["rec_id", "dataset", "subject", "session", "task", "group"]
    keep += [c for c in recordings.columns if c.startswith("meta_")]
    return win.drop(columns=["end"]).merge(recordings[keep], on="rec_id", how="left")


def pretrain_mask(win: pd.DataFrame) -> np.ndarray:
    """Windows allowed in contrastive pretraining (configs/splits.yaml)."""
    sp = splits()["pretrain"]
    m = np.zeros(len(win), bool)
    if sp.get("phone"):
        m |= (win["dataset"] == "phone").to_numpy()
    m |= ((win["dataset"] == "cogbci") & win["session"].isin(sp.get("cogbci_sessions", []))).to_numpy()
    held = splits()["held_out"]
    m &= ~((win["dataset"] == "cogbci") & win["session"].isin(held.get("cogbci_sessions", []))).to_numpy()
    if held.get("meditation"):
        m &= ~(win["dataset"] == "meditation").to_numpy()
    return m


class Store:
    """All recordings in memory, normalised per recording, with window slicing."""

    def __init__(self, root: Path | None = None, rec_ids: list[str] | None = None):
        root = root or processed_dir()
        self.recordings = pd.read_parquet(root / "recordings.parquet")
        self.segments = pd.read_parquet(root / "segments.parquet")
        if rec_ids is not None:
            self.recordings = self.recordings[self.recordings["rec_id"].isin(rec_ids)]
            self.segments = self.segments[self.segments["rec_id"].isin(rec_ids)]
        c = cfg()
        self.fs, self.body_fs, self.gaze_fs = c["eeg"]["fs"], c["body"]["fs"], c["body"]["gaze_fs"]
        self.win_len = c["windows"]["length"]
        self.data: dict[str, dict[str, np.ndarray]] = {}
        for rid in self.recordings["rec_id"]:
            z = np.load(root / "recordings" / f"{rid}.npz")
            d = {k: z[k] for k in z.files}
            d["eeg"] = robust_scale(d["eeg"].astype(np.float32))  # stays float16 in memory
            if "ibi" in d:
                d["ibi_z"] = zscore_valid(d["ibi"], d["ibi_valid"])
            if "gsr" in d:
                d["gsr_z"] = zscore_valid(d["gsr"], np.ones_like(d["gsr"], np.uint8))
            self.data[rid] = d
        win = window_table(self.recordings, self.segments)
        if len(win):   # drop windows that would run past the end of the stored data
            n_samp = {r: d["eeg"].shape[1] for r, d in self.data.items()}
            fits = [(t + self.win_len) * self.fs <= n_samp[r] for r, t in zip(win["rec_id"], win["start"])]
            win = win[np.array(fits)].reset_index(drop=True)
        self.windows = win

    # --- slicing -------------------------------------------------------------------
    def eeg(self, rid: str, start: float) -> np.ndarray:
        a = int(round(start * self.fs))
        return self.data[rid]["eeg"][:, a: a + int(self.win_len * self.fs)]

    def body(self, rid: str, start: float, key: str = "ibi_z", lag: float = 0.0) -> np.ndarray | None:
        d = self.data[rid]
        if key not in d:
            return None
        n = int(self.win_len * self.body_fs)
        a = int(round((start + lag) * self.body_fs))
        x = d[key][a: a + n]
        if key == "ibi_z":
            v = d["ibi_valid"][a: a + n]
            x = np.stack([x, v.astype(np.float32)]) if len(x) == n else None
        else:
            x = x[None] if len(x) == n else None
        return x

    def gaze(self, rid: str, start: float) -> np.ndarray | None:
        d = self.data[rid]
        if "gaze" not in d:
            return None
        a, n = int(round(start * self.gaze_fs)), int(self.win_len * self.gaze_fs)
        return d["gaze"][:, a: a + n]

    def has_body(self, win: pd.DataFrame, key: str = "ibi_z", min_valid: float = 0.8) -> np.ndarray:
        ok = np.zeros(len(win), bool)
        n = int(self.win_len * self.body_fs)
        for i, (rid, t) in enumerate(zip(win["rec_id"], win["start"])):
            d = self.data[rid]
            if key not in d:
                continue
            a = int(round(t * self.body_fs))
            if a + n > len(d[key]):
                continue
            ok[i] = d["ibi_valid"][a: a + n].mean() >= min_valid if key == "ibi_z" else True
        return ok


def robust_scale(x: np.ndarray, clip: float = 20.0) -> np.ndarray:
    """Per-channel median/IQR scaling over the whole recording, then clipping."""
    med = np.median(x, axis=1, keepdims=True)
    q75, q25 = np.percentile(x, [75, 25], axis=1, keepdims=True)
    iqr = np.maximum(q75 - q25, 1e-6)
    # float16 halves memory (~6 GB of EEG in total); batches are cast back to float32
    return np.clip((x - med) / iqr, -clip, clip).astype(np.float16)


def zscore_valid(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    v = valid.astype(bool)
    if v.sum() < 2:
        return np.zeros_like(x, dtype=np.float32)
    mu, sd = x[v].mean(), x[v].std() + 1e-6
    return ((x - mu) / sd).astype(np.float32)


@dataclass
class GroupBatchSampler:
    """Each batch = `groups_per_batch` groups x `per_group` windows.

    A group is one person (phone) or person-session (COG-BCI). Logits between different
    groups are masked in the loss, so every negative comes from the same person.
    """
    groups: np.ndarray          # group label per window
    groups_per_batch: int = 4
    per_group: int = 32
    seed: int = 0

    def __post_init__(self):
        self.index = {g: np.flatnonzero(self.groups == g) for g in np.unique(self.groups)}
        self.index = {g: ix for g, ix in self.index.items() if len(ix) >= 4}
        self.rng = np.random.default_rng(self.seed)

    def __iter__(self):
        pools = {g: self.rng.permutation(ix).tolist() for g, ix in self.index.items()}
        while True:
            live = [g for g, p in pools.items() if len(p) >= 4]
            if not live:
                return
            chosen = self.rng.choice(live, size=min(self.groups_per_batch, len(live)), replace=False)
            batch = []
            for g in chosen:
                take, pools[g] = pools[g][: self.per_group], pools[g][self.per_group:]
                batch += take
            yield np.array(batch)

    def __len__(self):
        n = sum(int(np.ceil(len(ix) / self.per_group)) for ix in self.index.values())
        return max(1, n // self.groups_per_batch)


def negative_mask(groups: np.ndarray, rec_ids: np.ndarray, starts: np.ndarray, exclusion: float) -> np.ndarray:
    """True where (i, j) must NOT be used as a negative: other group, or same recording and
    within `exclusion` seconds (overlapping windows). The diagonal (positives) stays False."""
    other_group = groups[:, None] != groups[None, :]
    near = (rec_ids[:, None] == rec_ids[None, :]) & (np.abs(starts[:, None] - starts[None, :]) < exclusion)
    m = other_group | near
    np.fill_diagonal(m, False)
    return m
