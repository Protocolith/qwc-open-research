#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate C: does an unlabelled, source-side-free ABSTAIN signal predict which
transferred pairs (from the Gate B pool) will actually be usable?

Sentinel's operational contract (see qwc_sentinel_eic_thesis_and_sota_gate) promises
CLEAR / ALERT / ABSTAIN, not just a score. Gate B already measured that a transferred
threshold is more often usable than competitors' — but it never showed the system can
tell, WITHOUT seeing target labels, when a specific transfer is one of the bad ones.
That is what Gate C tests.

Feature (must be computable in real deployment, before any label is ever seen):
`early_alarm_rate` — the fraction of points in the first K=500 points of the target
stream where the score (using the threshold ALREADY fixed by Gate B's calibration)
fires. This uses no labels: an operator watching a live feed can compute this from
day one, the same way they can watch any monitor's raw alert rate.

Ground truth (only used for evaluation, never as a feature): the `usable` flag Gate B
already computed per pair (FPR in [1%, 15%] over the pair's labelled-normal points).

Protocol (preregistered BEFORE computing any Gate C number):
  1. Split TARGET FAMILIES (not pairs — several pairs share a target family's
     series, so splitting by pair would leak) into train/holdout with a NEW seed,
     independent of the seeds used to build the Gate B pool itself.
  2. On TRAIN pairs only, pick a single ABSTAIN cutoff on |early_alarm_rate - 0.05|
     that maximises Youden's J (sensitivity for catching bad pairs + specificity
     for not flagging good ones - 1) against the already-known `usable` label.
  3. Apply that FIXED cutoff, unmodified, to HOLDOUT pairs. Report the holdout
     confusion matrix and Fisher's exact test — nothing about the cutoff is chosen
     after seeing holdout data.

Honest scope note: the Gate B pool has ~22 distinct target families, so an
honest 50/50 split leaves roughly 10-11 families (and correspondingly few dozen
pairs) per side. This is a first, likely underpowered pass — reported as such,
not oversold.

Usage:
  python3 scripts/research/bench/qwc_tsb_ad_gate_c.py \
    --tsb-root /tmp/TSB-AD --dataset-dir /tmp/TSB-AD-U-data/TSB-AD-U \
    --run docs/proofs/hist/GateB-TSB-AD-family-transfer.json \
    --run docs/proofs/hist/GateB-expanded-TSB-AD-family-transfer.json \
    --prefer docs/proofs/hist/GateB-expanded-TSB-AD-family-transfer.json \
    --out docs/proofs/hist/GateC-abstain-signal.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwc_tsb_ad_gate_b as gate_b  # noqa: E402  (reuse the exact same scoring code)

EARLY_WINDOW = 500     # unlabelled points observed right after a threshold is deployed
NEW_SEED = 20260822    # fixed before computing a single Gate C number; distinct from Gate B's seeds
CUTOFF_GRID = [round(float(x), 2) for x in np.arange(0.01, 0.51, 0.01)]  # plain floats: avoids numpy int64/bool_ leaking into sums and JSON


def _load_pooled_ground_truth(run_paths: list[Path], prefer: Path) -> dict[tuple[str, str], dict]:
    """Same dedup rule as qwc_tsb_ad_gate_b_pool.py: on overlap, the preferred run wins."""
    pooled: dict[tuple[str, str], dict] = {}
    for path in run_paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        for row in run["per_pair"]:
            if "methods" not in row or "QWC-LSHIFT-fixed" not in row.get("methods", {}):
                continue
            key = (row["source_family"], row["target_family"])
            if key not in pooled or path == prefer:
                pooled[key] = {"from_run": path.name,
                               "cal_series_per_family": run["protocol"]["cal_series_per_family"],
                               "target_series_per_family": run["protocol"]["target_series_per_family"],
                               "threshold": row["methods"]["QWC-LSHIFT-fixed"]["threshold"],
                               "usable": row["methods"]["QWC-LSHIFT-fixed"]["usable"]}
    return pooled


def _early_alarm_rate(dataset_dir: Path, family: str, target_series_per_family: int,
                       threshold: float, by_family: dict) -> float | None:
    rows = sorted(by_family[family], key=lambda r: r["first"])[:target_series_per_family]
    rates = []
    for row in rows:
        windowed = gate_b._target_window(row)
        if windowed is None:
            continue
        values, _labels = windowed
        score = gate_b.score_qwc(values)
        early = score[:EARLY_WINDOW]
        if len(early) < 50:
            continue
        rates.append(float(np.mean(early > threshold)))
    return float(np.mean(rates)) if rates else None


def youden_j(cutoff: float, sample: list[dict]) -> float:
    """Sensitivity (catching truly not-usable pairs) + specificity (leaving truly
    usable pairs alone) - 1. Module-level so the cutoff-selection logic itself has a
    unit test independent of any TSB-AD data."""
    pred_abstain = [r["deviation"] > cutoff for r in sample]
    actual_bad = [not r["usable"] for r in sample]
    tp = sum(p and a for p, a in zip(pred_abstain, actual_bad))
    fn = sum((not p) and a for p, a in zip(pred_abstain, actual_bad))
    tn = sum((not p) and (not a) for p, a in zip(pred_abstain, actual_bad))
    fp = sum(p and (not a) for p, a in zip(pred_abstain, actual_bad))
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return sens + spec - 1.0


def main() -> None:
    global NEW_SEED
    parser = argparse.ArgumentParser(description="Gate C: unlabelled ABSTAIN signal vs Gate B ground truth")
    parser.add_argument("--tsb-root", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--prefer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=NEW_SEED,
                         help="train/holdout split seed; MUST be fixed before this run, never reused to justify a different outcome")
    args = parser.parse_args()
    NEW_SEED = args.seed

    ground_truth = _load_pooled_ground_truth(args.run, args.prefer)
    print(f"Loaded ground truth for {len(ground_truth)} pooled pairs")

    file_list_path = args.tsb_root / "Datasets" / "File_List" / "TSB-AD-U-Eva.csv"
    import csv
    with file_list_path.open(newline="", encoding="utf-8") as handle:
        names = [row["file_name"] for row in csv.DictReader(handle) if row.get("file_name")]
    by_family = gate_b._catalog(args.dataset_dir, names)

    # ---- Step 1: preregister the target-family train/holdout split, BEFORE any feature ----
    target_families = sorted({tgt for _src, tgt in ground_truth})
    rng = np.random.default_rng(NEW_SEED)
    shuffled = target_families.copy()
    rng.shuffle(shuffled)
    split = len(shuffled) // 2
    train_families, holdout_families = set(shuffled[:split]), set(shuffled[split:])
    print(f"Preregistered split: {len(train_families)} train families, "
          f"{len(holdout_families)} holdout families (seed={NEW_SEED})")
    print(f"  train: {sorted(train_families)}")
    print(f"  holdout: {sorted(holdout_families)}")

    # ---- Step 2: compute the unlabelled early-alarm-rate feature per pair ----------
    feature_cache: dict[str, dict[int, float | None]] = {}  # family -> tgt_series_count -> rate
    started = time.perf_counter()
    rows = []
    for (src, tgt), gt in sorted(ground_truth.items()):
        key = f"{tgt}::{gt['target_series_per_family']}::{round(gt['threshold'], 6)}"
        if key not in feature_cache:
            feature_cache[key] = _early_alarm_rate(
                args.dataset_dir, tgt, gt["target_series_per_family"], gt["threshold"], by_family)
        rate = feature_cache[key]
        if rate is None:
            continue
        rows.append({
            "source_family": src, "target_family": tgt, "split": "train" if tgt in train_families else "holdout",
            "early_alarm_rate": rate, "deviation": abs(rate - gate_b.TARGET_FA), "usable": bool(gt["usable"]),
        })
    print(f"Feature computed for {len(rows)}/{len(ground_truth)} pairs in {time.perf_counter()-started:.0f}s")

    train = [r for r in rows if r["split"] == "train"]
    holdout = [r for r in rows if r["split"] == "holdout"]
    print(f"train pairs: {len(train)}, holdout pairs: {len(holdout)}")

    # ---- Step 3: fit the ABSTAIN cutoff on TRAIN only -------------------------------
    if len(train) < 10:
        print("\nTRAIN set too small (<10 pairs) — Gate C cannot be fit responsibly. Aborting with INSUFFICIENT-DATA.")
        verdict, best_cutoff, holdout_report, cost_curve = "INSUFFICIENT-DATA", None, {}, []
    else:
        j_scores = [(c, youden_j(c, train)) for c in CUTOFF_GRID]
        best_cutoff, best_j = max(j_scores, key=lambda t: t[1])
        print(f"\nBest cutoff on TRAIN: |deviation| > {best_cutoff} (Youden's J = {best_j:.3f})")

        # ---- Step 4: apply the FIXED cutoff to HOLDOUT, never refit ----------------
        pred_abstain = [r["deviation"] > best_cutoff for r in holdout]
        actual_bad = [not r["usable"] for r in holdout]
        tp = sum(p and a for p, a in zip(pred_abstain, actual_bad))
        fn = sum((not p) and a for p, a in zip(pred_abstain, actual_bad))
        tn = sum((not p) and (not a) for p, a in zip(pred_abstain, actual_bad))
        fp = sum(p and (not a) for p, a in zip(pred_abstain, actual_bad))
        coverage = tp / (tp + fn) if (tp + fn) else None       # of the truly-bad pairs, how many we caught
        false_abstain = fp / (fp + tn) if (fp + tn) else None  # of the truly-good pairs, how many we wrongly flagged
        n_bad_holdout, n_good_holdout = tp + fn, tn + fp
        p_fisher = None
        if min(n_bad_holdout, n_good_holdout) >= 1:
            p_fisher = float(stats.fisher_exact([[tp, fn], [fp, tn]]).pvalue)

        holdout_report = {
            "n_holdout_pairs": len(holdout), "n_truly_bad": n_bad_holdout, "n_truly_good": n_good_holdout,
            "confusion": {"tp_abstained_and_was_bad": tp, "fn_trusted_but_was_bad": fn,
                          "tn_trusted_and_was_good": tn, "fp_abstained_but_was_good": fp},
            "coverage_of_bad_pairs": round(coverage, 4) if coverage is not None else None,
            "false_abstain_rate_on_good_pairs": round(false_abstain, 4) if false_abstain is not None else None,
            "p_fisher_exact": round(p_fisher, 6) if p_fisher is not None else None,
        }
        print(f"\nHOLDOUT ({len(holdout)} pairs, {n_bad_holdout} truly not-usable, {n_good_holdout} truly usable):")
        print(f"  coverage of bad pairs (caught by ABSTAIN):  {holdout_report['coverage_of_bad_pairs']}")
        print(f"  false-abstain rate on good pairs (cost):    {holdout_report['false_abstain_rate_on_good_pairs']}")
        print(f"  Fisher exact p:                             {holdout_report['p_fisher_exact']}")

        if p_fisher is not None and p_fisher < 0.05 and coverage is not None and coverage > false_abstain:
            verdict = "ABSTAIN-SIGNAL-WORKS"
        elif n_bad_holdout < 5 or n_good_holdout < 5:
            verdict = "HOLDOUT-TOO-SMALL"
        else:
            verdict = "NO-SIGNAL-DEMONSTRATED"
        print(f"\nVERDICT Gate C: {verdict}")

        # ---- Cost curve: DIAGNOSTIC ONLY. Every cutoff applied to the SAME untouched
        # holdout, purely to show the tradeoff shape. The headline result above still
        # comes from best_cutoff (chosen on train, before any holdout number existed);
        # nothing here is used to pick a different "better-looking" cutoff after the
        # fact — that would be exactly the post-hoc criterion-shopping this project's
        # own rules forbid.
        cost_curve = []
        for c in CUTOFF_GRID:
            pa = [r["deviation"] > c for r in holdout]
            ab = [not r["usable"] for r in holdout]
            ctp = sum(p and a for p, a in zip(pa, ab))
            cfn = sum((not p) and a for p, a in zip(pa, ab))
            ctn = sum((not p) and (not a) for p, a in zip(pa, ab))
            cfp = sum(p and (not a) for p, a in zip(pa, ab))
            cost_curve.append({
                "cutoff": c,
                "coverage": round(ctp / (ctp + cfn), 4) if (ctp + cfn) else None,
                "false_abstain_rate": round(cfp / (cfp + ctn), 4) if (cfp + ctn) else None,
                "is_selected_cutoff": bool(c == best_cutoff),
            })

    payload = {
        "benchmark": "Gate C: unlabelled early-alarm-rate as an ABSTAIN signal, evaluated on preregistered holdout",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": NEW_SEED,
        "early_window_points": EARLY_WINDOW,
        "n_pooled_pairs_with_ground_truth": len(ground_truth),
        "n_pairs_with_feature_computed": len(rows),
        "split": {"train_families": sorted(train_families), "holdout_families": sorted(holdout_families),
                   "n_train_pairs": len(train), "n_holdout_pairs": len(holdout)},
        "cutoff_selection": {"grid": CUTOFF_GRID, "best_cutoff": best_cutoff,
                              "selected_on": "train_only_never_touched_holdout"},
        "holdout_result": holdout_report,
        "cost_curve_diagnostic_only": cost_curve,
        "verdict": verdict,
        "per_pair": rows,
        "notes": ("Feature (early_alarm_rate) is computed from unlabelled target-stream behaviour only, "
                  "using the threshold Gate B already fixed at calibration time — no target labels are read "
                  "before the ABSTAIN decision. Ground truth (usable) and cutoff selection are strictly "
                  "separated: cutoff is chosen on TRAIN pairs only, evaluated once on untouched HOLDOUT pairs."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
