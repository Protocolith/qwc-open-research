#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Pool the two Gate B runs into ONE deduplicated, non-overlapping analysis.

Why this exists: the first Gate B run (seed=20260820, 40 preregistered pairs) and
the expanded run (seed=20260821, 80 preregistered pairs) share 11 (source, target)
family pairs by construction — both draw from the same 506-pair universe with fixed
seeds, and 11/40 (27.5%) of the first run's pairs happen to reappear in the second.
Reporting both runs' significance tests side by side, as the first drafts of this
work did, overstates the evidence: it is not two independent confirmations, it is
one overlapping dataset presented twice. This script builds the honest single
number: every UNIQUE (source, target) family pair counted exactly once, preferring
the expanded run's version when a pair appears in both (it used more calibration
and target series per family: 3/4 vs 2/3), then re-derives the "best drift
competitor" and all three comparisons from that pooled, non-duplicated set.

Input: the two already-saved Gate B result JSONs. No new scoring — this is a
methodologically-necessary aggregation pass, not a new preregistered experiment.

Usage:
  python3 scripts/research/bench/qwc_tsb_ad_gate_b_pool.py \
    --run docs/proofs/hist/GateB-TSB-AD-family-transfer.json \
    --run docs/proofs/hist/GateB-expanded-TSB-AD-family-transfer.json \
    --prefer docs/proofs/hist/GateB-expanded-TSB-AD-family-transfer.json \
    --out docs/proofs/hist/GateB-pooled-TSB-AD-family-transfer.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Pool Gate B runs into one deduplicated analysis")
    parser.add_argument("--run", action="append", required=True, type=Path,
                         help="a Gate B result.json; pass twice for two runs")
    parser.add_argument("--prefer", type=Path, required=True,
                         help="which of the --run files wins ties for a pair present in both")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in args.run]
    prefer_idx = args.run.index(args.prefer)

    # ---- Step 1: dedupe by (source_family, target_family), preferring --prefer ----
    pooled_by_pair: dict[tuple[str, str], dict] = {}
    source_run: dict[tuple[str, str], str] = {}
    for order, (run, path) in enumerate(zip(runs, args.run)):
        for row in run["per_pair"]:
            if "methods" not in row or not row["methods"]:
                continue
            key = (row["source_family"], row["target_family"])
            already = pooled_by_pair.get(key)
            take_this = already is None or order == prefer_idx
            if take_this:
                pooled_by_pair[key] = row
                source_run[key] = path.name

    scored_pairs = list(pooled_by_pair.values())
    n_run1_only = sum(1 for k, v in source_run.items())
    print(f"Loaded {len(args.run)} run(s): " + ", ".join(f"{p.name} ({len(r['per_pair'])} listed pairs)"
                                                          for p, r in zip(args.run, runs)))
    print(f"Pooled, deduplicated, non-overlapping pairs: {len(scored_pairs)}")

    methods = sorted({m for row in scored_pairs for m in row["methods"]})
    ours = "QWC-LSHIFT-fixed"

    # ---- Step 2: recompute summary + best-by-drift competitor on the POOLED set ----
    by_method: dict[str, dict[str, list]] = {m: defaultdict(list) for m in methods}
    for row in scored_pairs:
        for name, vals in row["methods"].items():
            by_method[name]["fa_drift"].append(vals["fa_drift"])
            by_method[name]["event_recall"].append(vals["event_recall"])
            by_method[name]["usable"].append(1.0 if vals["usable"] else 0.0)

    summary = {}
    for name in methods:
        d = by_method[name]
        if not d["fa_drift"]:
            summary[name] = {"n_pairs": 0}
            continue
        summary[name] = {
            "n_pairs": len(d["fa_drift"]),
            "fa_drift_mean": round(float(np.mean(d["fa_drift"])), 4),
            "event_recall_mean": round(float(np.mean(d["event_recall"])), 4),
            "usable_share": round(float(np.mean(d["usable"])), 4),
        }

    print(f"\n{'method':<20}{'n_pairs':>9}{'fa_drift':>12}{'usable':>10}{'recall':>10}")
    for name in methods:
        s = summary[name]
        if s.get("n_pairs", 0) == 0:
            print(f"{name:<20}{'0':>9}"); continue
        print(f"{name:<20}{s['n_pairs']:>9}{s['fa_drift_mean']:>12.4f}"
              f"{s['usable_share']:>10.0%}{s['event_recall_mean']:>10.3f}")

    competitors = [m for m in methods if m != ours and summary.get(m, {}).get("n_pairs", 0) >= 10]
    idx_common = [i for i, r in enumerate(scored_pairs)
                  if ours in r["methods"] and all(c in r["methods"] for c in competitors)]
    best_by_drift = min(competitors, key=lambda c: summary[c]["fa_drift_mean"])
    ours_drift = np.array([scored_pairs[i]["methods"][ours]["fa_drift"] for i in idx_common])
    ours_recall = np.array([scored_pairs[i]["methods"][ours]["event_recall"] for i in idx_common])
    comp_drift = np.array([scored_pairs[i]["methods"][best_by_drift]["fa_drift"] for i in idx_common])
    comp_recall = np.array([scored_pairs[i]["methods"][best_by_drift]["event_recall"] for i in idx_common])
    ours_usable = np.array([scored_pairs[i]["methods"][ours]["usable"] for i in idx_common])
    comp_usable = np.array([scored_pairs[i]["methods"][best_by_drift]["usable"] for i in idx_common])

    rng = np.random.default_rng(20260820)  # deterministic bootstrap seed for this aggregation pass only

    def paired_stat(a, b):
        g = a - b
        if len(g) < 10 or not np.any(g != 0):
            return {"delta": float(np.mean(g)) if len(g) else None, "ci95": None, "p": None}
        p = float(stats.wilcoxon(g).pvalue)
        bs = np.array([np.mean(rng.choice(g, len(g), replace=True)) for _ in range(4000)])
        return {"delta": round(float(g.mean()), 4),
                "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                "p": round(p, 6)}

    drift_stat = paired_stat(ours_drift, comp_drift)
    recall_stat = paired_stat(ours_recall, comp_recall)

    b = int(np.sum(ours_usable.astype(bool) & ~comp_usable.astype(bool)))
    c = int(np.sum(~ours_usable.astype(bool) & comp_usable.astype(bool)))
    discordant = b + c
    usable_stat = {"ours_usable": int(ours_usable.sum()), "competitor_usable": int(comp_usable.sum()),
                   "discordant_pairs": discordant, "ours_only": b, "competitor_only": c,
                   "p_exact_mcnemar": round(float(stats.binomtest(min(b, c), discordant, 0.5).pvalue), 6)
                                      if discordant >= 6 else None}

    print(f"\nPool: {len(idx_common)} paired pairs; best competitor by drift (on the pool): {best_by_drift}")
    print(f"fa_drift (ours - best): {drift_stat}")
    print(f"event_recall (ours - best): {recall_stat}")
    print(f"usable-share McNemar (ours vs {best_by_drift}): {usable_stat}")

    src_families = sorted({k[0] for k in pooled_by_pair})
    tgt_families = sorted({k[1] for k in pooled_by_pair})
    all_families = sorted(set(src_families) | set(tgt_families))
    print(f"\nFamilies represented in the pool: {len(all_families)} (as source: {len(src_families)}, "
          f"as target: {len(tgt_families)})")

    payload = {
        "benchmark": "TSB-AD-U Gate B POOLED: deduplicated union of both preregistered runs",
        "source_runs": [p.name for p in args.run],
        "preferred_on_overlap": args.prefer.name,
        "n_pooled_pairs": len(scored_pairs),
        "families_represented": all_families,
        "n_families_represented": len(all_families),
        "pairs": [{"source_family": k[0], "target_family": k[1], "from_run": source_run[k]}
                  for k in sorted(pooled_by_pair)],
        "summary": summary,
        "comparison": {
            "n_paired_pairs": len(idx_common),
            "best_drift_competitor": best_by_drift,
            "fa_drift_ours_minus_best": drift_stat,
            "event_recall_ours_minus_best": recall_stat,
            "usable_share_mcnemar_ours_vs_best": usable_stat,
        },
        "notes": ("This is a deduplication/aggregation pass over two already-run, already-saved "
                  "Gate B results, not a new experiment: it removes double-counting of the 11 "
                  "(source, target) family pairs that both runs happened to draw, then recomputes "
                  "every statistic once on the union."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
