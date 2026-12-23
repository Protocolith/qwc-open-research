#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate A: fixed QWC L-SHIFT score on the official TSB-AD-U evaluation split.

This runner exists to make a falsifiable external comparison, not to manufacture a
leaderboard win. It deliberately freezes the current QWC score (WR=60, WB=180,
MIN_HISTORY=500), uses the official TSB-AD metrics implementation, and never reads
labels when generating a QWC score.

The TSB-AD checkout and its datasets are external dependencies. Obtain them from
the official Apache-2.0 repository and point --tsb-root to that checkout. The
runner stores only metric summaries and dataset hashes, never copies TSB-AD data.

Example:
  python3 scripts/research/bench/qwc_tsb_ad_gate_a.py \
    --tsb-root /path/to/TSB-AD \
    --out data/benchmark_runs/qwc_tsb_ad_gate_a_001/result.json

To rescore official TSB-AD model outputs on exactly the same files:
  --competitor-score COPOD=/path/to/TSB-AD/benchmark_exp/eval/score/uni/COPOD

This is Gate A only. Cross-domain source-threshold transfer (the Sentinel claim)
belongs to the separately preregistered Gate B protocol.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats


QWC_WR = 60
QWC_WB = 180
QWC_MIN_HISTORY = 500


def qwc_lshift_score(
    values: np.ndarray,
    *,
    wr: int = QWC_WR,
    wb: int = QWC_WB,
    min_history: int = QWC_MIN_HISTORY,
) -> np.ndarray:
    """Current causal QWC L-SHIFT score, byte-for-byte-equivalent in meaning to R4.

    At time ``i`` both windows end before ``i``. The online empirical CDF is built
    only from previous raw scores, so labels and future values cannot influence an
    output. ``bisect`` keeps the history sorted without repeatedly sorting it.
    """
    if values.ndim != 1:
        raise ValueError("QWC Gate A requires one selected univariate channel")
    if wb <= wr or wr < 2:
        raise ValueError("require 2 <= wr < wb")
    if min_history < 1:
        raise ValueError("min_history must be positive")

    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("series contains non-finite values after TSB-AD dropna")
    raw = np.zeros(len(x), dtype=float)
    for i in range(wb, len(x)):
        recent = x[i - wr:i]
        reference = x[i - wb:i - wr]
        recent_sd = recent.std()
        reference_sd = reference.std()
        if recent_sd < 1e-12 or reference_sd < 1e-12:
            continue
        raw[i] = stats.wasserstein_distance(
            (recent - recent.mean()) / recent_sd,
            (reference - reference.mean()) / reference_sd,
        )

    scores = np.zeros(len(x), dtype=float)
    history: list[float] = []
    for i in range(wb, len(x)):
        if len(history) >= min_history:
            scores[i] = bisect.bisect_left(history, float(raw[i])) / len(history)
        bisect.insort(history, float(raw[i]))
    return scores


def _git_head(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _import_official_metrics(tsb_root: Path) -> tuple[Callable[..., dict[str, float]], Callable[..., int]]:
    """Import metric code from the caller's immutable official TSB-AD checkout."""
    if not (tsb_root / "TSB_AD" / "evaluation" / "metrics.py").is_file():
        raise FileNotFoundError(f"not a TSB-AD checkout: {tsb_root}")
    sys.path.insert(0, str(tsb_root))
    from TSB_AD.evaluation.metrics import get_metrics  # type: ignore[import-not-found]
    from TSB_AD.utils.slidingWindows import find_length_rank  # type: ignore[import-not-found]

    return get_metrics, find_length_rank


def _parse_competitors(values: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--competitor-score must be NAME=PATH")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        path = Path(raw_path).expanduser().resolve()
        if not name or not path.is_dir():
            raise ValueError(f"invalid competitor score directory: {value}")
        if name in out:
            raise ValueError(f"duplicate competitor name: {name}")
        out[name] = path
    return out


def _domain_from_name(filename: str) -> str:
    parts = Path(filename).stem.split("_")
    return parts[4] if len(parts) > 4 and parts[2:3] == ["id"] else "unknown"


def _finite_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    return {
        name: (float(value) if np.isfinite(value) else None)
        for name, value in metrics.items()
    }


def _read_tsb_series(path: Path, channel: int) -> tuple[np.ndarray, np.ndarray]:
    """Read one TSB-AD CSV with the same missing-row policy as ``pandas.dropna``."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Label" not in reader.fieldnames:
            raise ValueError("missing Label column")
        feature_names = [name for name in reader.fieldnames if name != "Label"]
        if channel >= len(feature_names):
            raise ValueError(f"channel {channel} is out of range for {len(feature_names)} columns")
        selected = feature_names[channel]
        values: list[float] = []
        labels: list[int] = []
        for row in reader:
            try:
                value = float(row[selected])
                label = int(float(row["Label"]))
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(value):
                values.append(value)
                labels.append(label)
    if not values:
        raise ValueError("no finite rows after dropna-equivalent parsing")
    return np.asarray(values, dtype=float), np.asarray(labels, dtype=int)


def _read_file_list(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "file_name" not in reader.fieldnames:
            raise ValueError("TSB-AD file list must have a file_name column")
        return [row["file_name"] for row in reader if row.get("file_name")]


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row.get("metrics")]
    metrics: dict[str, list[float]] = defaultdict(list)
    domains: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    runtimes: list[float] = []
    for row in successful:
        runtimes.append(row["runtime_s"])
        for key, value in row["metrics"].items():
            if value is not None:
                metrics[key].append(value)
                domains[row["domain"]][key].append(value)
    return {
        "n_success": len(successful),
        "n_failed": len(rows) - len(successful),
        "mean": {key: float(np.mean(values)) for key, values in metrics.items() if values},
        "median": {key: float(np.median(values)) for key, values in metrics.items() if values},
        "runtime_s": {
            "total": float(np.sum(runtimes)),
            "median_per_series": float(np.median(runtimes)) if runtimes else None,
        },
        "by_domain_mean": {
            domain: {key: float(np.mean(values)) for key, values in values_by_metric.items() if values}
            for domain, values_by_metric in sorted(domains.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QWC Gate A on official TSB-AD-U data")
    parser.add_argument("--tsb-root", required=True, type=Path, help="official TSB-AD checkout")
    parser.add_argument("--dataset-dir", type=Path, help="default: <tsb-root>/Datasets/TSB-AD-U")
    parser.add_argument("--file-list", type=Path, help="default: <tsb-root>/Datasets/File_List/TSB-AD-U-Eva.csv")
    parser.add_argument("--out", required=True, type=Path, help="explicit result JSON path")
    parser.add_argument("--channel", type=int, default=0, help="univariate channel index; default 0")
    parser.add_argument("--limit", type=int, help="run only the first N listed files for a smoke test")
    parser.add_argument("--wr", type=int, default=QWC_WR, help="fixed recent-window length")
    parser.add_argument("--wb", type=int, default=QWC_WB, help="fixed reference-window length")
    parser.add_argument("--min-history", type=int, default=QWC_MIN_HISTORY, help="fixed online-CDF warm-up")
    parser.add_argument(
        "--competitor-score",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="official TSB-AD .npy score directory; may be supplied more than once",
    )
    args = parser.parse_args()

    tsb_root = args.tsb_root.expanduser().resolve()
    dataset_dir = (args.dataset_dir or tsb_root / "Datasets" / "TSB-AD-U").expanduser().resolve()
    file_list_path = (args.file_list or tsb_root / "Datasets" / "File_List" / "TSB-AD-U-Eva.csv").expanduser().resolve()
    if not dataset_dir.is_dir() or not file_list_path.is_file():
        raise FileNotFoundError("TSB-AD dataset directory or evaluation file list is missing")
    if args.channel < 0:
        raise ValueError("channel must be non-negative")
    competitors = _parse_competitors(args.competitor_score)
    get_metrics, find_length_rank = _import_official_metrics(tsb_root)

    names = _read_file_list(file_list_path)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        names = names[:args.limit]
    if not names:
        raise ValueError("evaluation file list is empty")

    methods = {"QWC-LSHIFT-fixed": None, **competitors}
    result_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in methods}
    print(f"Gate A: {len(names)} TSB-AD-U files · QWC WR={args.wr}, WB={args.wb}, history={args.min_history}")
    print("Metrics are imported from the supplied official TSB-AD checkout; no labels enter QWC scoring.\n")
    started = time.perf_counter()

    for index, filename in enumerate(names, 1):
        data_path = dataset_dir / filename
        try:
            values, labels = _read_tsb_series(data_path, args.channel)
            sliding_window = int(find_length_rank(values.reshape(-1, 1), rank=1))
            file_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()[:16]
        except Exception as exc:  # noqa: BLE001
            for method in methods:
                result_rows[method].append({"file": filename, "domain": _domain_from_name(filename), "error": str(exc)})
            print(f"  [{index:4d}/{len(names)}] {filename}: INPUT ERROR {type(exc).__name__}")
            continue

        for method, score_dir in methods.items():
            row: dict[str, Any] = {
                "file": filename,
                "domain": _domain_from_name(filename),
                "n": int(len(labels)),
                "dataset_sha256_16": file_hash,
            }
            try:
                tick = time.perf_counter()
                if score_dir is None:
                    score = qwc_lshift_score(values, wr=args.wr, wb=args.wb, min_history=args.min_history)
                else:
                    score = np.load(score_dir / f"{Path(filename).stem}.npy")
                score = np.asarray(score, dtype=float).reshape(-1)
                if len(score) != len(labels) or not np.isfinite(score).all():
                    raise ValueError("score must be finite and have the same length as labels")
                row["runtime_s"] = round(time.perf_counter() - tick, 6)
                row["metrics"] = _finite_metrics(get_metrics(score, labels, slidingWindow=sliding_window))
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {exc}"
            result_rows[method].append(row)

        print(f"  [{index:4d}/{len(names)}] {filename}")

    out = args.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "TSB-AD-U Gate A: standard anomaly-detection evaluation",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": "NO-SUPERIORITY-CLAIM",
        "claim_boundary": "This run may falsify or support standard-metric competitiveness only; it cannot establish the separate zero-configuration portability claim.",
        "tsb_ad": {
            "root": str(tsb_root),
            "commit": _git_head(tsb_root),
            "dataset_dir": str(dataset_dir),
            "file_list": str(file_list_path),
            "n_listed": len(names),
            "official_metric_module": "TSB_AD.evaluation.metrics.get_metrics",
        },
        "qwc_config": {
            "method": "causal normalised-window Wasserstein L-SHIFT",
            "channel": args.channel,
            "wr": args.wr,
            "wb": args.wb,
            "min_history": args.min_history,
            "labels_used_to_score": False,
        },
        "competitors": {name: str(path) for name, path in competitors.items()},
        "methods": {method: {"summary": _summary(rows), "per_file": rows} for method, rows in result_rows.items()},
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")
    for method, rows in result_rows.items():
        summary = _summary(rows)
        vus_pr = summary["mean"].get("VUS-PR")
        print(f"  {method}: success={summary['n_success']}/{len(rows)} mean VUS-PR={vus_pr}")


if __name__ == "__main__":
    main()
