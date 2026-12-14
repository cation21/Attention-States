#!/usr/bin/env python3
"""Download the raw datasets. Standard library only, resumable, size/MD5-checked.

    python scripts/download.py openneuro ds007537 --tag 2.0.2 --out C:/attn-data/raw/ds007537
    python scripts/download.py openneuro ds001787 --tag 1.1.1 --out C:/attn-data/raw/ds001787
    python scripts/download.py cogbci --subjects 1-15 --out C:/attn-data/raw/cogbci

Re-running skips files that are already complete, so an interrupted download just resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OPENNEURO_GQL = "https://openneuro.org/crn/graphql"
COGBCI_RECORD = "7413650"  # Zenodo, COG-BCI version 4 (fixed electrode names)
CHUNK = 1 << 20


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def openneuro_files(ds: str, tag: str) -> list[dict]:
    q = ('{ snapshot(datasetId: "%s", tag: "%s") { files(recursive: true) '
         '{ filename size urls directory } } }' % (ds, tag))
    files = _post_json(OPENNEURO_GQL, {"query": q})["data"]["snapshot"]["files"]
    return [{"path": f["filename"], "size": f["size"], "url": f["urls"][0], "md5": None}
            for f in files if not f["directory"] and f["urls"]]


def cogbci_files(subjects: list[int]) -> list[dict]:
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{COGBCI_RECORD}", timeout=60) as r:
        rec = json.load(r)
    wanted = {f"sub-{s:02d}.zip" for s in subjects}
    out = []
    for f in rec["files"]:
        key = f["key"]
        if key.endswith(".zip") and key not in wanted:
            continue
        md5 = f["checksum"].split(":", 1)[1] if f.get("checksum", "").startswith("md5:") else None
        out.append({"path": key, "size": f["size"], "url": f["links"]["self"], "md5": md5})
    return out


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(block)
    return h.hexdigest()


def fetch(item: dict, root: Path, retries: int = 10) -> str:
    """Retry until `retries` consecutive attempts make no progress (dropped connections that
    still moved the .part file forward do not count, so a flaky link finishes eventually)."""
    dest = root / item["path"]
    if dest.exists() and dest.stat().st_size == item["size"]:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    attempt = 0
    while attempt < retries:
        attempt += 1
        before = part.stat().st_size if part.exists() else 0
        try:
            have = part.stat().st_size if part.exists() else 0
            if have > item["size"]:
                part.unlink()
                have = 0
            req = urllib.request.Request(item["url"], headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:      # server ignored Range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    while block := r.read(CHUNK):
                        f.write(block)
            if part.stat().st_size != item["size"]:
                raise IOError(f"size {part.stat().st_size} != {item['size']}")
            if item["md5"] and md5sum(part) != item["md5"]:
                part.unlink()
                raise IOError("md5 mismatch")
            part.replace(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001 - retry anything network-shaped
            now = part.stat().st_size if part.exists() else 0
            if now > before:
                attempt = 0                       # progress made: reset the budget
            print(f"  retry {attempt}/{retries} {item['path']} @ {now / 1e6:.0f} MB: {e}", flush=True)
            time.sleep(min(60, 5 * max(attempt, 1)))
    return "FAILED"


def parse_range(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["openneuro", "cogbci"])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("--tag")
    ap.add_argument("--subjects", default="1-15")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    items = (openneuro_files(args.dataset, args.tag) if args.source == "openneuro"
             else cogbci_files(parse_range(args.subjects)))
    total = sum(i["size"] for i in items)
    print(f"{len(items)} files, {total / 1e9:.2f} GB -> {root}", flush=True)
    (root / "_manifest.json").write_text(json.dumps(items, indent=1))

    done_bytes, failed = 0, []
    big_first = sorted(items, key=lambda i: -i["size"])
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fetch, i, root): i for i in big_first}
        for n, fut in enumerate(as_completed(futs), 1):
            item, status = futs[fut], fut.result()
            done_bytes += item["size"]
            if status == "FAILED":
                failed.append(item["path"])
            if item["size"] > 5e6 or status == "FAILED":
                print(f"[{n}/{len(items)}] {done_bytes / total:6.1%} {status:6} {item['path']}", flush=True)
    print("DONE" if not failed else f"FAILED: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
