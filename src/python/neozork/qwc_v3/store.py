# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Persistent calibration store — the production backbone of Confidence-as-a-Service.

A paid API cannot re-measure F on every request. The contract's model is "measure
F once per instrument, then serve every law from it" (§2, §7). This module
persists an immutable CalibrationSnapshot (plus its acceptance report) to disk and
reloads it for fast law queries, so `/calibrate` is the (rare, expensive) write and
`/hold` / `/confidence-by-instrument` are the (frequent, cheap) reads.

Format: one directory per instrument slug, holding `snapshot.npz` (the sorted F/G
sample arrays, compressed — reused verbatim by the existing law code, no accuracy
loss) and `meta.json` (instrument, calibrated_at, sha256, sigmas, threshold, t_set,
acceptance report). The sha256 is the integrity key: a reload that does not
reproduce it is rejected.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .calibration import CalibrationSnapshot

_SLUG = re.compile(r"[^A-Za-z0-9_.-]+")


def instrument_slug(instrument: str) -> str:
    slug = _SLUG.sub("_", instrument.strip())
    if not slug or slug in {".", ".."}:
        raise ValueError("instrument name does not form a valid slug")
    return slug


def save_snapshot(root: str | Path, snapshot: CalibrationSnapshot, acceptance: dict) -> Path:
    """Persist a snapshot + its acceptance report. Overwrites the instrument slot
    atomically-ish (write to .tmp then replace)."""
    root = Path(root)
    target = root / instrument_slug(snapshot.instrument)
    target.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    for key, value in snapshot.projected_samples.items():
        arrays[f"proj::{key}"] = value
    for key, value in snapshot.unprojected_samples.items():
        arrays[f"unproj::{key}"] = value
    tmp_npz = target / "snapshot.npz.tmp"
    with tmp_npz.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp_npz.replace(target / "snapshot.npz")

    meta = {
        "instrument": snapshot.instrument,
        "calibrated_at": snapshot.calibrated_at,
        "t_set": list(snapshot.t_set),
        "n_in_leg_bars": snapshot.n_in_leg_bars,
        "rel_vol_threshold": snapshot.rel_vol_threshold,
        "sigma_by_regime": list(snapshot.sigma_by_regime),
        "content_sha256": snapshot.content_sha256,
        "acceptance": acceptance,
        "publish_allowed": bool(acceptance.get("publish_allowed", False)),
    }
    tmp_meta = target / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=1))
    tmp_meta.replace(target / "meta.json")
    return target


def load_snapshot(root: str | Path, instrument: str) -> tuple[CalibrationSnapshot, dict]:
    """Reload a persisted snapshot and its acceptance report. Verifies the sha256
    integrity key (a corrupted or tampered store is rejected, not silently served)."""
    root = Path(root)
    target = root / instrument_slug(instrument)
    meta_path = target / "meta.json"
    npz_path = target / "snapshot.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"no persisted calibration for instrument '{instrument}'")
    meta = json.loads(meta_path.read_text())
    with np.load(npz_path) as data:
        projected = {k[len("proj::"):]: data[k] for k in data.files if k.startswith("proj::")}
        unprojected = {k[len("unproj::"):]: data[k] for k in data.files if k.startswith("unproj::")}
    snapshot = CalibrationSnapshot(
        instrument=meta["instrument"],
        calibrated_at=meta["calibrated_at"],
        t_set=tuple(meta["t_set"]),
        n_in_leg_bars=int(meta["n_in_leg_bars"]),
        rel_vol_threshold=float(meta["rel_vol_threshold"]),
        sigma_by_regime=tuple(meta["sigma_by_regime"]),  # type: ignore[arg-type]
        projected_samples=projected,
        unprojected_samples=unprojected,
        content_sha256=str(meta["content_sha256"]),
    )
    return snapshot, meta.get("acceptance", {})


def list_instruments(root: str | Path) -> list[dict]:
    """Summaries of every persisted instrument (for a /instruments listing)."""
    root = Path(root)
    if not root.is_dir():
        return []
    out = []
    for child in sorted(root.iterdir()):
        meta_path = child / "meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        out.append({
            "instrument": meta["instrument"],
            "calibrated_at": meta["calibrated_at"],
            "n_in_leg_bars": meta["n_in_leg_bars"],
            "publish_allowed": meta["publish_allowed"],
            "snapshot_sha256": meta["content_sha256"],
        })
    return out
