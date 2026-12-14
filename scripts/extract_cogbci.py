#!/usr/bin/env python3
"""Unpack only the COG-BCI files we use (N-back + resting state, all sessions) from each subject zip.

    python scripts/extract_cogbci.py                 # raw/cogbci/sub-XX.zip -> raw/cogbci/sub-XX/...
    python scripts/extract_cogbci.py --delete-zips   # free ~1 GB per subject afterwards
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attn.common import cfg, raw_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-zips", action="store_true")
    args = ap.parse_args()
    root = raw_dir() / "cogbci"
    tasks = set(cfg()["cogbci"]["tasks"])
    for zp in sorted(root.glob("sub-*.zip")):
        with zipfile.ZipFile(zp) as z:
            keep = [n for n in z.namelist()
                    if "/eeg/" in n and Path(n).stem in tasks and Path(n).suffix in {".set", ".fdt"}]
            for n in keep:
                # Zips 03-15 nest an extra folder (sub-03/sub-03/ses-S1/...): keep only the
                # last sub-XX/ses-*/eeg/<file> part so every subject has the same layout.
                parts = n.split("/")
                start = max(i for i, p in enumerate(parts) if p.startswith("sub-"))
                dest = root.joinpath(*parts[start:])
                if dest.exists() and dest.stat().st_size == z.getinfo(n).file_size:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                with z.open(n) as src, open(tmp, "wb") as out:   # z.open checks the CRC
                    shutil.copyfileobj(src, out, 1 << 20)
                tmp.replace(dest)
        print(f"{zp.name}: {len(keep)} files")
        if args.delete_zips:
            zp.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
