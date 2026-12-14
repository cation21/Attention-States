"""One loader per dataset, all returning the same Recording format.

A recording is one continuous file. `group` is the unit a training batch is drawn from:
a person (phone) or a person-session (COG-BCI, meditation), so negatives are always
from the same person and the model cannot separate windows by recognising people.
Only windows that lie fully inside a segment are ever used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Recording:
    rec_id: str
    dataset: str
    subject: str
    session: str
    task: str
    group: str
    eeg: np.ndarray                       # float32 [C, T] uV at cfg eeg.fs
    segments: list[dict]                  # {start, end, label, ...extra numeric fields}
    ibi: np.ndarray | None = None         # float32 [T4] seconds, 4 Hz
    ibi_valid: np.ndarray | None = None   # uint8 [T4]
    gsr: np.ndarray | None = None         # float32 [T4]
    gaze: np.ndarray | None = None        # float32 [4, Tg] pupil, x, y, valid at gaze_fs
    meta: dict = field(default_factory=dict)


def get_loader(name: str):
    if name == "phone":
        from attn.datasets.phone import load_all
    elif name == "cogbci":
        from attn.datasets.cogbci import load_all
    elif name == "meditation":
        from attn.datasets.meditation import load_all
    else:
        raise ValueError(name)
    return load_all
