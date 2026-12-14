#!/usr/bin/env python3
"""Raw datasets -> processed/ (what gets uploaded to Kaggle).

    python scripts/preprocess.py phone cogbci meditation
    python scripts/preprocess.py phone --subjects sub-01 sub-02     # quick check

Writes, per recording, processed/recordings/<rec_id>.npz (+ .json metadata), then collates
processed/recordings.parquet and processed/segments.parquet. Existing recordings are skipped
unless --force, so a crash or a new dataset only redoes what is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attn.common import cfg, montage, processed_dir  # noqa: E402
from attn.datasets import Recording, get_loader  # noqa: E402


def save(rec: Recording, out: Path) -> None:
    arrays = {"eeg": rec.eeg.astype(np.float16)}
    for k in ("ibi", "ibi_valid", "gsr", "gaze"):
        v = getattr(rec, k)
        if v is not None:
            arrays[k] = v
    np.savez(out / f"{rec.rec_id}.npz", **arrays)
    meta = {
        "rec_id": rec.rec_id, "dataset": rec.dataset, "subject": rec.subject, "session": rec.session,
        "task": rec.task, "group": rec.group, "n_channels": int(rec.eeg.shape[0]),
        "duration_s": rec.eeg.shape[1] / cfg()["eeg"]["fs"],
        "has_cardiac": rec.ibi is not None, "has_gsr": rec.gsr is not None, "has_gaze": rec.gaze is not None,
        "cardiac_valid_frac": float(rec.ibi_valid.mean()) if rec.ibi_valid is not None else 0.0,
        "eeg_clip_frac": float((np.abs(rec.eeg) > 500).mean()),
        **{f"meta_{k}": v for k, v in rec.meta.items()},
        "segments": rec.segments,
    }
    (out / f"{rec.rec_id}.json").write_text(json.dumps(meta, default=_py))


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    return str(v)


def collate(root: Path) -> None:
    recs, segs = [], []
    for p in sorted((root / "recordings").glob("*.json")):
        m = json.loads(p.read_text())
        for i, s in enumerate(m.pop("segments")):
            segs.append({"rec_id": m["rec_id"], "seg": i, **s})
        recs.append(m)
    pd.DataFrame(recs).to_parquet(root / "recordings.parquet", index=False)
    pd.DataFrame(segs).to_parquet(root / "segments.parquet", index=False)
    (root / "montage.txt").write_text("\n".join(montage()) + "\n")
    print(f"collated {len(recs)} recordings, {len(segs)} segments -> {root}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=["phone", "cogbci", "meditation"])
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    root = processed_dir()
    out = root / "recordings"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        subs = args.subjects
        if name == "cogbci" and subs:
            subs = [int(s.split("-")[-1]) for s in subs]
        t0 = time.time()
        for rec in get_loader(name)(subs):
            if (out / f"{rec.rec_id}.npz").exists() and not args.force:
                continue
            save(rec, out)
            print(f"  {rec.rec_id}: {rec.eeg.shape[1] / cfg()['eeg']['fs']:.0f}s, "
                  f"{len(rec.segments)} segments, cardiac={rec.ibi is not None}", flush=True)
        print(f"{name}: done in {time.time() - t0:.0f}s")
    collate(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
