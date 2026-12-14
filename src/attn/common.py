"""Shared config, paths and small helpers. Every script goes through here."""
from __future__ import annotations

import json
import os
import random
from functools import lru_cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"
ON_KAGGLE = Path("/kaggle/input").exists()


@lru_cache
def cfg() -> dict:
    return yaml.safe_load((CONFIGS / "common.yaml").read_text())


@lru_cache
def splits() -> dict:
    return yaml.safe_load((CONFIGS / "splits.yaml").read_text())


def data_root() -> Path:
    """Local: ATTN_DATA or configs/common.yaml. Kaggle: the attached dataset holding recordings.parquet."""
    if os.environ.get("ATTN_DATA"):
        return Path(os.environ["ATTN_DATA"])
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").rglob("recordings.parquet"))
        if hits:
            return hits[0].parents[1]   # .../processed/recordings.parquet -> dataset root
    return Path(cfg()["paths"]["data_root"])


def raw_dir() -> Path:
    return data_root() / "raw"


def processed_dir() -> Path:
    return data_root() / "processed"


def runs_dir() -> Path:
    root = Path("/kaggle/working/runs") if ON_KAGGLE else data_root() / "runs"
    root.mkdir(parents=True, exist_ok=True)
    return root


@lru_cache
def montage() -> list[str]:
    """Canonical channel list shared by all datasets (one name per line, '#' comments)."""
    path = REPO / cfg()["paths"]["montage"]
    return [ln.split("#")[0].strip() for ln in path.read_text().splitlines() if ln.split("#")[0].strip()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")
