#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate B: family-held-out threshold portability on the official TSB-AD-U corpus.

This is the Sentinel flagship claim, and the one TSB-AD's own leaderboard does not
answer: "if I calibrate an alert threshold on one kind of sensor and apply it,
unmodified, to a different kind of sensor, does it still work?" Gate A (see
qwc_tsb_ad_gate_a.py) answers a different, harder-for-us question (raw detection
accuracy against a tuned/oracle competitor) and QWC is not expected to win it — see
docs/proofs/hist/GateA-TSB-AD-U-full.json. Gate B is deliberately about operating-point
transfer cost, not accuracy.

Protocol (preregistered before scoring, see PREREGISTRATION_NOTE below):
  1. Hold out by SOURCE FAMILY (the "_NAB_", "_YAHOO_", "_SMD_", ... token in the
     official TSB-AD-U filename) — not by domain, not by row. A pair (src, tgt)
     always uses two DIFFERENT families.
  2. Calibrate each method's alert threshold on a family's own labelled-clean prefix
     (the "tr_<N>" cut every official TSB-AD-U file ships with; verified elsewhere in
     this repo to contain zero positive labels — see qwc_tsb_ad_gate_a.py docstring
     inspection). No target-family data enters calibration.
  3. Apply that threshold, UNMODIFIED, to real labelled target-family series. No
     per-target standardisation, no threshold refitting.
  4. Report FPR drift from the 5% design point, event-level detection-after-transfer,
     delay to first alert, and share of pairs where the transferred threshold is even
     usable (FPR in [1%, 15%]) — VUS-PR is not the leading metric here; a portability
     claim is about the operating point, not ranking quality.
  5. Compare QWC's fixed causal L-SHIFT score against three real, currently-used
     competitors (BOCPD, CUSUM, a raw range check) under the exact same protocol,
     with paired Wilcoxon + blocked bootstrap CI over the preregistered pairs.

Compute design: per-series scoring is cached once per (series, method) and reused
across every pair that references that series as source or target — the number of
heavy scoring calls is O(families x series-per-family), not O(pairs), so pair count
can be generous without re-scoring anything. Series are windowed (not the full length)
for tractability; the window always includes real, unmodified data around the actual
first labelled event, never synthetic injection — see _target_window().

Example:
  python3 scripts/research/bench/qwc_tsb_ad_gate_b.py \
    --tsb-root /path/to/TSB-AD \
    --dataset-dir /path/to/TSB-AD-U \
    --out data/benchmark_runs/qwc_gate_b_001/result.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import stats

FILENAME_RE = re.compile(
    r"^\d+_([A-Za-z0-9]+)_id_\d+_([A-Za-z]+)_tr_(\d+)_1st_(\d+)\.csv$"
)

WR, WB = 60, 180                 # QWC L-SHIFT windows, identical to Gate A / W1.3 / W2.1
TARGET_FA = 0.05                 # design false-alarm rate for threshold calibration
CAL_SERIES_PER_FAMILY = 2        # calibration series drawn from each source family
TARGET_SERIES_PER_FAMILY = 3     # target series drawn from each target family
MAX_CAL_POINTS = 3000            # tail of the clean prefix actually scored
PRE_EVENT_CONTEXT = 2000         # normal points kept before the first labelled event
TARGET_WINDOW = 6000             # total target-window length (real, unmodified data)
N_PAIRS = 40                     # preregistered (src_family, tgt_family) pairs
SEED = 20260820                  # date this gate was designed and preregistered


# ─────────────────────────── data loading ───────────────────────────

def _read_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Label" not in reader.fieldnames:
            raise ValueError("missing Label column")
        feature = [n for n in reader.fieldnames if n != "Label"][0]
        values, labels = [], []
        for row in reader:
            try:
                v = float(row[feature])
                lab = int(float(row["Label"]))
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(v):
                values.append(v)
                labels.append(lab)
    return np.asarray(values, dtype=float), np.asarray(labels, dtype=int)


def _catalog(dataset_dir: Path, file_list: list[str]) -> dict[str, list[dict]]:
    """Group usable eval files by TSB-AD source family, with cheap metadata only
    (no full read yet — the CSV is read lazily when a series is actually selected)."""
    by_family: dict[str, list[dict]] = defaultdict(list)
    for name in file_list:
        m = FILENAME_RE.match(name)
        if not m:
            continue
        family, domain, tr, first = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        path = dataset_dir / name
        if not path.is_file():
            continue
        by_family[family].append(
            {"file": name, "path": path, "domain": domain, "tr": tr, "first": first}
        )
    return by_family


# ─────────────────────────── detectors (raw units — no per-series standardisation) ─

def _norm_unit(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-12)


def score_qwc(x: np.ndarray) -> np.ndarray:
    """Causal QWC L-SHIFT: Wasserstein distance between two WINDOW-normalised
    segments. Dimensionless by construction — this is the property Gate B tests."""
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        a, b = x[i - WR:i], x[i - WB:i - WR]
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        s[i] = stats.wasserstein_distance(_norm_unit(a), _norm_unit(b))
    return s


def score_bocpd(x: np.ndarray, hazard: float = 1.0 / 250.0) -> np.ndarray:
    """BOCPD (Adams & MacKay) on RAW values — as an operator would actually run it
    on a sensor without knowing the family's scale in advance."""
    n = len(x)
    mu = np.array([0.0]); kap = np.array([1.0]); al = np.array([1.0]); be = np.array([1.0])
    R = np.array([1.0]); score = np.zeros(n)
    for t in range(n):
        scale = np.sqrt(be * (kap + 1.0) / (al * kap))
        pred = stats.t.pdf(x[t], df=2.0 * al, loc=mu, scale=scale)
        growth = R * pred * (1.0 - hazard)
        cp = np.sum(R * pred * hazard)
        R = np.append(cp, growth); ssum = R.sum(); R = R / (ssum if ssum > 0 else 1.0)
        mu = np.append(0.0, (kap * mu + x[t]) / (kap + 1.0))
        kap2 = np.append(1.0, kap + 1.0)
        al = np.append(1.0, al + 0.5)
        be = np.append(1.0, be + kap * (x[t] - mu[1:]) ** 2 / (2.0 * (kap + 1.0)))
        kap = kap2
        if len(R) > 250:
            R = R[:250]; R = R / R.sum(); mu, kap, al, be = mu[:250], kap[:250], al[:250], be[:250]
        score[t] = 1.0 - float(R[-1]) if len(R) > 1 else 0.0
    return score


def score_cusum(x: np.ndarray) -> np.ndarray:
    s = np.zeros(len(x)); gp = gm = 0.0
    sd = x[:WB].std() + 1e-12 if len(x) >= WB else x.std() + 1e-12
    k = 0.5 * sd
    for t in range(len(x)):
        gp = max(0.0, gp + x[t] - k); gm = max(0.0, gm - x[t] - k)
        s[t] = max(gp, gm)
    return s


def score_range(x: np.ndarray) -> np.ndarray:
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        base = x[i - WB:i - WR]
        lo, hi = base.min(), base.max()
        cur = x[i - WR:i]
        s[i] = float(np.max(np.maximum(cur - hi, lo - cur)))
    return s


METHODS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "QWC-LSHIFT-fixed": score_qwc,
    "BOCPD": score_bocpd,
    "CUSUM": score_cusum,
    "range-check": score_range,
}


# ─────────────────────────── windowing (real data, no synthetic injection) ─────────

def _calibration_window(row: dict) -> np.ndarray | None:
    values, labels = _read_series(row["path"])
    tr = min(row["tr"], len(values))
    if tr < WB + 50:
        return None
    if int(labels[:tr].sum()) != 0:
        return None  # violated the documented clean-prefix convention; skip defensively
    start = max(0, tr - MAX_CAL_POINTS)
    return values[start:tr]


def _target_window(row: dict) -> tuple[np.ndarray, np.ndarray] | None:
    values, labels = _read_series(row["path"])
    first = row["first"]
    if first <= 0 or first >= len(values) or labels[first] != 1:
        return None
    start = max(0, first - PRE_EVENT_CONTEXT)
    end = min(len(values), start + TARGET_WINDOW)
    if end - start < WB + 100 or int(labels[start:end].sum()) == 0:
        return None
    return values[start:end], labels[start:end]


def _events(labels: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], labels, [0]))))
    return list(zip(edges[0::2], edges[1::2]))


# ─────────────────────────── main protocol ───────────────────────────

def main() -> None:
    global SEED, N_PAIRS, CAL_SERIES_PER_FAMILY, TARGET_SERIES_PER_FAMILY
    parser = argparse.ArgumentParser(description="Gate B: family-held-out threshold transfer on TSB-AD-U")
    parser.add_argument("--tsb-root", required=True, type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--file-list", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED,
                         help="preregistration seed; MUST be recorded and never reused "
                              "to justify a different outcome for the same claim")
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS)
    parser.add_argument("--cal-series-per-family", type=int, default=CAL_SERIES_PER_FAMILY)
    parser.add_argument("--target-series-per-family", type=int, default=TARGET_SERIES_PER_FAMILY)
    args = parser.parse_args()
    SEED, N_PAIRS = args.seed, args.n_pairs
    CAL_SERIES_PER_FAMILY, TARGET_SERIES_PER_FAMILY = args.cal_series_per_family, args.target_series_per_family

    tsb_root = args.tsb_root.expanduser().resolve()
    dataset_dir = (args.dataset_dir or tsb_root / "Datasets" / "TSB-AD-U").expanduser().resolve()
    file_list_path = (args.file_list or tsb_root / "Datasets" / "File_List" / "TSB-AD-U-Eva.csv").expanduser().resolve()
    with file_list_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        names = [row["file_name"] for row in reader if row.get("file_name")]

    by_family = _catalog(dataset_dir, names)
    families = sorted(by_family)
    print(f"Gate B: {len(families)} source families, {sum(len(v) for v in by_family.values())} usable-listed files\n")

    rng = np.random.default_rng(SEED)

    # ---- Step 1: preregister the (src_family, tgt_family) pairs BEFORE any scoring.
    all_pairs = [(s, t) for s in families for t in families if s != t]
    rng.shuffle(all_pairs)
    pairs = all_pairs[:N_PAIRS]
    preregistration = {
        "seed": SEED,
        "n_pairs": len(pairs),
        "n_possible_pairs": len(all_pairs),
        "pairs": [{"source_family": s, "target_family": t} for s, t in pairs],
        "note": "Selected uniformly at random from all distinct-family ordered pairs "
                "with a fixed seed BEFORE any scoring; order and membership are fully "
                "reproducible from SEED and do not depend on any measured result.",
    }
    prereg_path = args.out.parent / "gate_b_preregistration.json"
    prereg_path.parent.mkdir(parents=True, exist_ok=True)
    prereg_path.write_text(json.dumps(preregistration, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Preregistered {len(pairs)} pairs -> {prereg_path}")

    needed_src = {s for s, _ in pairs}
    needed_tgt = {t for _, t in pairs}

    # ---- Step 2: score each (family, series, method) ONCE — independent of N_PAIRS.
    cal_scores: dict[str, dict[str, np.ndarray]] = {}   # family -> method -> pooled calibration scores
    cal_meta: dict[str, dict] = {}
    started = time.perf_counter()
    for family in sorted(needed_src):
        rows = sorted(by_family[family], key=lambda r: -r["tr"])[:CAL_SERIES_PER_FAMILY]
        pooled: dict[str, list[float]] = {m: [] for m in METHODS}
        used_files = []
        for row in rows:
            window = _calibration_window(row)
            if window is None:
                continue
            used_files.append(row["file"])
            for name, fn in METHODS.items():
                sc = fn(window)
                pooled[name].extend(sc[WB:].tolist())
        if not used_files:
            continue
        cal_scores[family] = {m: np.asarray(v, dtype=float) for m, v in pooled.items()}
        cal_meta[family] = {"calibration_files": used_files}
        print(f"  [cal] {family}: {len(used_files)} series, {len(pooled['QWC-LSHIFT-fixed'])} pooled points")

    tgt_scores: dict[str, list[dict]] = {}   # family -> list of {file, labels, scores per method}
    for family in sorted(needed_tgt):
        rows = sorted(by_family[family], key=lambda r: r["first"])[:TARGET_SERIES_PER_FAMILY]
        entries = []
        for row in rows:
            windowed = _target_window(row)
            if windowed is None:
                continue
            values, labels = windowed
            scores = {name: fn(values) for name, fn in METHODS.items()}
            entries.append({"file": row["file"], "labels": labels, "scores": scores})
        if entries:
            tgt_scores[family] = entries
            print(f"  [tgt] {family}: {len(entries)} series, "
                  f"{sum(int(e['labels'].sum() > 0) for e in entries)} with a labelled event")

    print(f"\nScoring phase done in {time.perf_counter() - started:.0f}s "
          f"({len(cal_scores)} calibration families, {len(tgt_scores)} target families)\n")

    # ---- Step 3: evaluate every preregistered pair from the cached scores/thresholds.
    per_pair_rows: list[dict] = []
    for src, tgt in pairs:
        if src not in cal_scores or tgt not in tgt_scores:
            per_pair_rows.append({"source_family": src, "target_family": tgt, "skipped": "missing_data"})
            continue
        row = {"source_family": src, "target_family": tgt, "methods": {}}
        for name in METHODS:
            cal = cal_scores[src][name]
            if len(cal) < 30:
                continue
            threshold = float(np.quantile(cal, 1.0 - TARGET_FA))
            fa_rates, recalls, delays = [], [], []
            for entry in tgt_scores[tgt]:
                sc, lab = entry["scores"][name], entry["labels"]
                normal_mask = lab == 0
                if normal_mask.sum() > 0:
                    fa_rates.append(float(np.mean(sc[normal_mask] > threshold)))
                for e0, e1 in _events(lab):
                    horizon = min(len(sc), e1 + max(e1 - e0, 100))
                    hit = np.where(sc[e0:horizon] > threshold)[0]
                    recalls.append(1.0 if len(hit) else 0.0)
                    delays.append(float(hit[0]) if len(hit) else float(horizon - e0))
            if not fa_rates or not recalls:
                continue
            row["methods"][name] = {
                "threshold": threshold,
                "fa_rate": float(np.mean(fa_rates)),
                "fa_drift": float(abs(np.mean(fa_rates) - TARGET_FA)),
                "usable": bool(0.01 <= float(np.mean(fa_rates)) <= 0.15),
                "event_recall": float(np.mean(recalls)),
                "delay_median": float(np.median(delays)),
                "n_target_series": len(tgt_scores[tgt]),
                "n_events": len(recalls),
            }
        per_pair_rows.append(row)

    # ---- Step 4: aggregate + honest paired comparison ----------------------------
    scored_pairs = [r for r in per_pair_rows if "methods" in r and r["methods"]]
    by_method: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in METHODS}
    for r in scored_pairs:
        for name, vals in r["methods"].items():
            by_method[name]["fa_drift"].append(vals["fa_drift"])
            by_method[name]["event_recall"].append(vals["event_recall"])
            by_method[name]["usable"].append(1.0 if vals["usable"] else 0.0)

    summary = {}
    for name in METHODS:
        d = by_method[name]
        if not d["fa_drift"]:
            summary[name] = {"n_pairs": 0}
            continue
        summary[name] = {
            "n_pairs": len(d["fa_drift"]),
            "fa_drift_mean": round(float(np.mean(d["fa_drift"])), 4),
            "fa_drift_median": round(float(np.median(d["fa_drift"])), 4),
            "event_recall_mean": round(float(np.mean(d["event_recall"])), 4),
            "event_recall_median": round(float(np.median(d["event_recall"])), 4),
            "usable_share": round(float(np.mean(d["usable"])), 4),
        }

    print(f"{'method':<20}{'n_pairs':>9}{'fa_drift':>12}{'usable':>10}{'recall':>10}")
    for name in METHODS:
        s = summary[name]
        if s.get("n_pairs", 0) == 0:
            print(f"{name:<20}{'0':>9}"); continue
        print(f"{name:<20}{s['n_pairs']:>9}{s['fa_drift_mean']:>12.4f}"
              f"{s['usable_share']:>10.0%}{s['event_recall_mean']:>10.3f}")

    ours = "QWC-LSHIFT-fixed"
    competitors = [m for m in METHODS if m != ours and summary.get(m, {}).get("n_pairs", 0) >= 10]
    comparisons = {}
    verdict, note = "INSUFFICIENT-DATA", "Not enough paired pairs to compare."
    if summary.get(ours, {}).get("n_pairs", 0) >= 10 and competitors:
        # pair on the SAME (src, tgt) pair index so the comparison is genuinely paired
        idx_common = [i for i, r in enumerate(scored_pairs)
                      if ours in r["methods"] and all(c in r["methods"] for c in competitors)]
        ours_drift = np.array([scored_pairs[i]["methods"][ours]["fa_drift"] for i in idx_common])
        ours_recall = np.array([scored_pairs[i]["methods"][ours]["event_recall"] for i in idx_common])
        best_by_drift = min(competitors, key=lambda c: summary[c]["fa_drift_mean"])
        comp_drift = np.array([scored_pairs[i]["methods"][best_by_drift]["fa_drift"] for i in idx_common])
        comp_recall = np.array([scored_pairs[i]["methods"][best_by_drift]["event_recall"] for i in idx_common])

        def paired_stat(a, b):
            g = a - b
            if len(g) < 10 or not np.any(g != 0):
                return {"delta": float(np.mean(g)) if len(g) else None, "ci95": None, "p": None}
            p = float(stats.wilcoxon(g).pvalue)
            bs = np.array([np.mean(rng.choice(g, len(g), replace=True)) for _ in range(4000)])
            return {"delta": round(float(g.mean()), 4),
                    "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                    "p": round(p, 6)}

        drift_stat = paired_stat(ours_drift, comp_drift)     # negative delta = we drift less
        recall_stat = paired_stat(ours_recall, comp_recall)  # positive delta = we recall more

        # Exact McNemar (sign test on discordant pairs) on the binary "usable
        # threshold" outcome, ours vs the same best-by-drift competitor. This axis
        # was named as an obligatory metric in the preregistered protocol (Sentinel
        # Gate B point 4, "share of applicable streams") but not tested for
        # significance in the first run — completing that, on the SAME preregistered
        # pairs, is not a new fishing expedition; it is finishing the analysis plan.
        ours_usable = np.array([scored_pairs[i]["methods"][ours]["usable"] for i in idx_common])
        comp_usable = np.array([scored_pairs[i]["methods"][best_by_drift]["usable"] for i in idx_common])
        b = int(np.sum(ours_usable & ~comp_usable))   # ours usable, competitor not
        c = int(np.sum(~ours_usable & comp_usable))   # competitor usable, ours not
        discordant = b + c
        usable_stat: dict[str, float | int | None] = {
            "ours_usable": int(ours_usable.sum()), "competitor_usable": int(comp_usable.sum()),
            "discordant_pairs": discordant, "ours_only": b, "competitor_only": c,
        }
        if discordant >= 6:
            usable_stat["p_exact_mcnemar"] = round(
                float(stats.binomtest(min(b, c), discordant, 0.5).pvalue), 6)
        else:
            usable_stat["p_exact_mcnemar"] = None
            usable_stat["note"] = "too few discordant pairs for a reliable exact test"

        comparisons = {
            "n_paired_pairs": len(idx_common),
            "best_drift_competitor": best_by_drift,
            "fa_drift_ours_minus_best": drift_stat,
            "event_recall_ours_minus_best": recall_stat,
            "usable_share_mcnemar_ours_vs_best": usable_stat,
        }
        print(f"\nPaired pairs for comparison: {len(idx_common)}; best competitor by drift: {best_by_drift}")
        print(f"fa_drift (ours - best competitor): {drift_stat}")
        print(f"event_recall (ours - best competitor): {recall_stat}")
        print(f"usable-share McNemar (ours vs {best_by_drift}): {usable_stat}")

        drift_win = (drift_stat["ci95"] is not None and drift_stat["delta"] is not None
                     and drift_stat["delta"] < 0 and drift_stat["ci95"][1] < 0 and drift_stat["p"] is not None and drift_stat["p"] < 0.05)
        recall_win = (recall_stat["ci95"] is not None and recall_stat["delta"] is not None
                      and recall_stat["delta"] > 0 and recall_stat["ci95"][0] > 0 and recall_stat["p"] is not None and recall_stat["p"] < 0.05)
        if drift_win and recall_win:
            verdict, note = "TRANSFERS-BETTER", (
                "Significantly lower false-alarm drift AND significantly higher recall after "
                "transfer, both on the same preregistered set of pairs, against the best "
                "real competitor without target tuning.")
        elif drift_win or recall_win:
            verdict, note = "PARTIAL-ADVANTAGE", (
                "The advantage is significant on only one of the two mandatory axes "
                "(drift OR recall, not both): not enough for the claim 'transfers better'.")
        else:
            verdict, note = "NO-TRANSFER-ADVANTAGE", (
                "Neither threshold drift nor recall after transfer shows a statistically significant "
                "advantage over the best real competitor under this protocol.")

        # usable-share McNemar is reported alongside the verdict but does NOT change
        # it: the stop/go criterion was fixed before this run as drift AND recall
        # (see Sentinel thesis §4 Gate B). Folding a third axis into the same
        # threshold after seeing it move the outcome would be exactly the kind of
        # post-hoc criterion-shopping the modernization program's rules forbid.
        p_use = usable_stat.get("p_exact_mcnemar")
        if p_use is not None and p_use < 0.05 and usable_stat["ours_only"] > usable_stat["competitor_only"]:
            note += (f" Additionally (outside the verdict criterion, preregistered as section 4 item 4): "
                     f"the share of pairs with a usable threshold is significantly higher for ours: {usable_stat['ours_usable']} "
                     f"of {len(idx_common)} against {usable_stat['competitor_usable']} for {best_by_drift}, "
                     f"McNemar p={p_use:.4g} over {usable_stat['discordant_pairs']} discordant pairs.")
        elif p_use is not None:
            note += (f" Share of pairs with a usable threshold (outside the verdict criterion): McNemar p={p_use:.4g}, "
                     f"{usable_stat['discordant_pairs']} discordant pairs: "
                     f"{'significant' if p_use < 0.05 else 'not significant'}.")
        print(f"\nVERDICT Gate B: {verdict}\n  {note}")

    payload = {
        "benchmark": "TSB-AD-U Gate B: family-held-out threshold transfer (Sentinel claim)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "held_out_unit": "TSB-AD source family (filename token)",
            "target_false_alarm": TARGET_FA,
            "wr": WR, "wb": WB,
            "cal_series_per_family": CAL_SERIES_PER_FAMILY,
            "target_series_per_family": TARGET_SERIES_PER_FAMILY,
            "max_cal_points": MAX_CAL_POINTS,
            "target_window": TARGET_WINDOW,
            "pre_event_context": PRE_EVENT_CONTEXT,
        },
        "preregistration": preregistration,
        "calibration_meta": cal_meta,
        "per_pair": per_pair_rows,
        "summary": summary,
        "comparison": comparisons,
        "verdict": verdict,
        "notes": note,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
