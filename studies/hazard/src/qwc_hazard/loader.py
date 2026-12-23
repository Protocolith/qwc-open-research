# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Resumable downloader for data.binance.vision spot 1h klines with a SHA-256 manifest.

Hard seal: months after 2025-12 are never requested (see MONTHS and assert in fetch).
Run:  nice -n 10 taskpolicy -b python -m qwc_hazard.loader   (max 2 worker threads)
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
MANIFEST = DATA / "manifest.json"
BASE = "https://data.binance.vision/data/spot/monthly/klines"
MONTHS = [f"{y}-{m:02d}" for y in range(2020, 2026) for m in range(1, 13)]
SEALED_AFTER = "2025-12"
_lock = threading.Lock()


def candidates() -> list[str]:
    return [s + "USDT" for s in json.loads((ROOT / "prereg.json").read_text())["data"]["universe_candidates_in_order"]]


def _load_manifest() -> dict:
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def _save_manifest(m: dict) -> None:
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=0, sort_keys=True))
    tmp.replace(MANIFEST)


def _get(url: str) -> bytes | None:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed after retries: {url}")


def fetch(sym: str, month: str, manifest: dict) -> str:
    assert month <= SEALED_AFTER, "2026 is sealed"
    key = f"{sym}-1h-{month}.zip"
    path = RAW / sym / key
    with _lock:
        ent = manifest.get(key)
    if ent and ent.get("status") == "missing":
        return "missing"
    if ent and ent.get("status") == "ok" and path.exists():
        return "cached"
    url = f"{BASE}/{sym}/1h/{key}"
    blob = _get(url)
    if blob is None:
        with _lock:
            manifest[key] = {"status": "missing"}
        return "missing"
    sha = hashlib.sha256(blob).hexdigest()
    chk = _get(url + ".CHECKSUM")
    if chk is not None:
        want = chk.decode().split()[0].lower()
        if want != sha:
            raise RuntimeError(f"checksum mismatch {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    with _lock:
        manifest[key] = {"status": "ok", "sha256": sha, "size": len(blob), "published_checksum_verified": chk is not None}
    return "ok"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    syms = candidates()
    # cheap pre-check: first and last month must exist, else the pair is skipped entirely
    todo: list[tuple[str, str]] = []
    for s in syms:
        a = fetch(s, MONTHS[0], manifest)
        b = fetch(s, MONTHS[-1], manifest)
        print(f"{s}: first={a} last={b}", flush=True)
        _save_manifest(manifest)
        if a == "missing" or b == "missing":
            continue
        todo += [(s, m) for m in MONTHS]
    done = 0
    t0 = time.time()

    def work(a: tuple[str, str]) -> str:
        return fetch(a[0], a[1], manifest)

    with ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(work, todo):
            done += 1
            if done % 100 == 0:
                with _lock:
                    _save_manifest(manifest)
                el = time.time() - t0
                print(f"progress {done}/{len(todo)} elapsed {el:.0f}s eta {el / done * (len(todo) - done):.0f}s", flush=True)
    _save_manifest(manifest)
    # universe: all 72 months present, first 36 in candidate order
    full = [s for s in syms if all(manifest.get(f"{s}-1h-{m}.zip", {}).get("status") == "ok" for m in MONTHS)]
    uni = full[:36]
    (DATA / "universe.json").write_text(json.dumps({"qualified": full, "universe": uni, "n": len(uni)}, indent=1))
    print("universe", len(uni), uni)


if __name__ == "__main__":
    sys.exit(main())
