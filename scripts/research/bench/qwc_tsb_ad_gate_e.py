#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate E: multi-tenant threshold transfer — tenant -> tenant WITHIN one system type.

Gate B proved a threshold transfers across physically DIFFERENT domains (NASA
telemetry -> cardiac -> water treatment). That is the heterogeneous-fleet story.
Gate E asks the question a SaaS/observability vendor actually has:

    "I monitor the same metric for thousands of tenants whose volumes differ by
     orders of magnitude. Can ONE alert rule serve all of them, or must I tune
     per tenant?"

That is a within-family transfer: server-machine -> another server-machine,
web-service -> another web-service, patient -> another patient. It is a HARDER
test than Gate B in one respect — same-kind series are more alike, so a
scale-bound competitor has a better chance of surviving the transfer untuned.
If QWC's advantage is real and not an artefact of cross-domain exoticism, it
must survive here too.

Family eligibility rule, FIXED BEFORE SCORING (no hand-picking):
    a family qualifies iff ALL of its series carry a single domain label
    (i.e. they differ by tenant, not by kind) AND it has >= MIN_SERIES usable
    series. This deterministically excludes UCR / YAHOO / NAB as mixed-kind
    collections, and it is computed from filenames alone, never from results.

Protocol is otherwise IDENTICAL to Gate B (same detectors, same metrics, same
statistics) so the two numbers are directly comparable.

Usage:
  python3 scripts/research/bench/qwc_tsb_ad_gate_e.py \
    --tsb-root /tmp/TSB-AD --dataset-dir /tmp/TSB-AD-U-data/TSB-AD-U \
    --out docs/proofs/hist/GateE-multitenant-transfer.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwc_tsb_ad_gate_b as gate_b  # noqa: E402  (identical detectors/metrics/windows)

SEED = 20260823
MIN_SERIES = 6            # a family needs at least this many usable series
MAX_SERIES_PER_FAMILY = 10
MAX_PAIRS_PER_FAMILY = 12
TARGET_FA = gate_b.TARGET_FA

# Vertical tags are DESCRIPTIVE ONLY — they never affect selection or the verdict.
VERTICAL = {
    "SMD": "SaaS/infra (Alibaba server machines)",
    "Exathlon": "SaaS/infra (Spark streaming jobs)",
    "WSD": "SaaS (web services)",
    "IOPS": "SaaS (service KPIs)",
    "NEK": "SaaS (web services)",
    "SVDB": "clinical (patients)",
    "MITDB": "clinical (patients)",
    "LTDB": "clinical (patients)",
    "OPPORTUNITY": "wearables (subjects)",
    "SMAP": "aerospace (spacecraft channels)",
    "MSL": "aerospace (spacecraft channels)",
    "Stock": "finance (instruments)",
    "TODS": "synthetic",
    "MGAB": "synthetic",
}


def main() -> None:
    global SEED
    parser = argparse.ArgumentParser(description="Gate E: tenant->tenant threshold transfer")
    parser.add_argument("--tsb-root", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    SEED = args.seed

    file_list = args.tsb_root / "Datasets" / "File_List" / "TSB-AD-U-Eva.csv"
    with file_list.open(newline="", encoding="utf-8") as handle:
        names = [r["file_name"] for r in csv.DictReader(handle) if r.get("file_name")]
    by_family = gate_b._catalog(args.dataset_dir, names)

    # ---- Step 1: eligibility by the fixed rule (single domain label per family) ----
    eligible, rejected = {}, {}
    for fam, rows in by_family.items():
        domains = {r["domain"] for r in rows}
        if len(domains) == 1 and len(rows) >= MIN_SERIES:
            eligible[fam] = rows
        else:
            rejected[fam] = ("mixed-kind" if len(domains) > 1 else "too-few-series",
                              sorted(domains), len(rows))
    print(f"Gate E: {len(eligible)} multi-tenant families eligible, {len(rejected)} rejected")
    for fam, (why, doms, n) in sorted(rejected.items()):
        print(f"  rejected {fam:<14} {why} (domains={doms}, n={n})")
    print()

    rng = np.random.default_rng(SEED)

    # ---- Step 2: preregister tenant pairs BEFORE any scoring ----------------------
    prereg_pairs = []
    for fam in sorted(eligible):
        rows = sorted(eligible[fam], key=lambda r: r["file"])[:MAX_SERIES_PER_FAMILY]
        idx_pairs = [(i, j) for i in range(len(rows)) for j in range(len(rows)) if i != j]
        rng.shuffle(idx_pairs)
        for i, j in idx_pairs[:MAX_PAIRS_PER_FAMILY]:
            prereg_pairs.append({"family": fam, "source_file": rows[i]["file"],
                                  "target_file": rows[j]["file"]})
    prereg = {
        "seed": SEED,
        "eligibility_rule": "family qualifies iff all its series share ONE domain label "
                            f"(tenant-differentiated, not kind-differentiated) and n>={MIN_SERIES}; "
                            "computed from filenames only, never from results",
        "eligible_families": sorted(eligible),
        "rejected_families": {k: v[0] for k, v in rejected.items()},
        "n_pairs": len(prereg_pairs),
        "pairs": prereg_pairs,
        "win_criterion": "same as Gate B: event recall after transfer significantly higher than "
                         "the best real competitor (paired Wilcoxon + bootstrap CI excluding zero) "
                         "AND usable-share exact McNemar significant; fa_drift reported honestly "
                         "whatever it shows.",
    }
    prereg_path = args.out.parent / "gate_e_preregistration.json"
    prereg_path.parent.mkdir(parents=True, exist_ok=True)
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Preregistered {len(prereg_pairs)} tenant pairs across {len(eligible)} families "
          f"-> {prereg_path}\n")

    # ---- Step 3: score every needed series ONCE (cal side and target side) --------
    row_by_file = {r["file"]: r for rows in by_family.values() for r in rows}
    need_cal = {p["source_file"] for p in prereg_pairs}
    need_tgt = {p["target_file"] for p in prereg_pairs}

    cal_scores: dict[str, dict[str, np.ndarray]] = {}
    tgt_scores: dict[str, dict] = {}
    started = time.perf_counter()

    for f in sorted(need_cal):
        window = gate_b._calibration_window(row_by_file[f])
        if window is None:
            continue
        cal_scores[f] = {m: fn(window)[gate_b.WB:] for m, fn in gate_b.METHODS.items()}
    print(f"  calibrated {len(cal_scores)}/{len(need_cal)} source tenants "
          f"({time.perf_counter()-started:.0f}s)")

    for f in sorted(need_tgt):
        windowed = gate_b._target_window(row_by_file[f])
        if windowed is None:
            continue
        values, labels = windowed
        tgt_scores[f] = {"labels": labels,
                          "scores": {m: fn(values) for m, fn in gate_b.METHODS.items()}}
    print(f"  scored {len(tgt_scores)}/{len(need_tgt)} target tenants "
          f"({time.perf_counter()-started:.0f}s)\n")

    # ---- Step 4: evaluate each preregistered tenant pair -------------------------
    per_pair = []
    for p in prereg_pairs:
        src, tgt = p["source_file"], p["target_file"]
        if src not in cal_scores or tgt not in tgt_scores:
            continue
        entry = tgt_scores[tgt]
        row = {"family": p["family"], "vertical": VERTICAL.get(p["family"], "?"),
               "source_file": src, "target_file": tgt, "methods": {}}
        for name in gate_b.METHODS:
            cal = cal_scores[src][name]
            if len(cal) < 30:
                continue
            threshold = float(np.quantile(cal, 1.0 - TARGET_FA))
            sc, lab = entry["scores"][name], entry["labels"]
            normal = lab == 0
            if normal.sum() == 0:
                continue
            fa = float(np.mean(sc[normal] > threshold))
            recalls, delays = [], []
            for e0, e1 in gate_b._events(lab):
                horizon = min(len(sc), e1 + max(e1 - e0, 100))
                hit = np.where(sc[e0:horizon] > threshold)[0]
                recalls.append(1.0 if len(hit) else 0.0)
                delays.append(float(hit[0]) if len(hit) else float(horizon - e0))
            if not recalls:
                continue
            row["methods"][name] = {
                "threshold": threshold, "fa_rate": fa,
                "fa_drift": float(abs(fa - TARGET_FA)),
                "usable": bool(0.01 <= fa <= 0.15),
                "event_recall": float(np.mean(recalls)),
                "delay_median": float(np.median(delays)),
                "n_events": len(recalls),
            }
        if row["methods"]:
            per_pair.append(row)

    scored = [r for r in per_pair if r["methods"]]
    print(f"Scored tenant pairs: {len(scored)}")
    if len(scored) < 20:
        args.out.write_text(json.dumps({"verdict": "INSUFFICIENT-DATA", "n": len(scored)},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
        print("Too few — INSUFFICIENT-DATA")
        return

    # ---- Step 5: aggregate exactly like Gate B -----------------------------------
    agg: dict[str, dict[str, list]] = {m: defaultdict(list) for m in gate_b.METHODS}
    for r in scored:
        for name, v in r["methods"].items():
            agg[name]["fa_drift"].append(v["fa_drift"])
            agg[name]["event_recall"].append(v["event_recall"])
            agg[name]["usable"].append(1.0 if v["usable"] else 0.0)

    summary = {}
    for name in gate_b.METHODS:
        d = agg[name]
        if not d["fa_drift"]:
            summary[name] = {"n_pairs": 0}
            continue
        summary[name] = {"n_pairs": len(d["fa_drift"]),
                          "fa_drift_mean": round(float(np.mean(d["fa_drift"])), 4),
                          "event_recall_mean": round(float(np.mean(d["event_recall"])), 4),
                          "usable_share": round(float(np.mean(d["usable"])), 4)}

    print(f"\n{'method':<20}{'n_pairs':>9}{'fa_drift':>12}{'usable':>10}{'recall':>10}")
    for name in gate_b.METHODS:
        s = summary[name]
        if s.get("n_pairs", 0) == 0:
            print(f"{name:<20}{'0':>9}"); continue
        print(f"{name:<20}{s['n_pairs']:>9}{s['fa_drift_mean']:>12.4f}"
              f"{s['usable_share']:>10.0%}{s['event_recall_mean']:>10.3f}")

    ours = "QWC-LSHIFT-fixed"
    competitors = [m for m in gate_b.METHODS if m != ours and summary.get(m, {}).get("n_pairs", 0) >= 10]
    idx = [i for i, r in enumerate(scored)
           if ours in r["methods"] and all(c in r["methods"] for c in competitors)]
    best = min(competitors, key=lambda c: summary[c]["fa_drift_mean"])

    def col(name, key):
        return np.array([scored[i]["methods"][name][key] for i in idx])

    def paired(a, b):
        g = a - b
        if len(g) < 10 or not np.any(g != 0):
            return {"delta": float(np.mean(g)) if len(g) else None, "ci95": None, "p": None}
        p = float(stats.wilcoxon(g).pvalue)
        bs = np.array([np.mean(rng.choice(g, len(g), replace=True)) for _ in range(4000)])
        return {"delta": round(float(g.mean()), 4),
                "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                          round(float(np.percentile(bs, 97.5)), 4)],
                "p": round(p, 6)}

    drift_stat = paired(col(ours, "fa_drift"), col(best, "fa_drift"))
    recall_stat = paired(col(ours, "event_recall"), col(best, "event_recall"))
    ou, cu = col(ours, "usable").astype(bool), col(best, "usable").astype(bool)
    b_only, c_only = int((ou & ~cu).sum()), int((~ou & cu).sum())
    disc = b_only + c_only
    usable_stat = {"ours_usable": int(ou.sum()), "competitor_usable": int(cu.sum()),
                   "discordant_pairs": disc, "ours_only": b_only, "competitor_only": c_only,
                   "p_exact_mcnemar": round(float(stats.binomtest(min(b_only, c_only), disc, 0.5).pvalue), 6)
                                      if disc >= 6 else None}

    print(f"\nPairs for comparison: {len(idx)}; best competitor by drift: {best}")
    print(f"fa_drift  (ours - best): {drift_stat}")
    print(f"recall    (ours - best): {recall_stat}")
    print(f"usable McNemar: {usable_stat}")

    # per-family breakdown (descriptive; the verdict is the aggregate)
    by_fam = defaultdict(lambda: defaultdict(list))
    for r in scored:
        for name, v in r["methods"].items():
            by_fam[r["family"]][name].append(v["event_recall"])
    print(f"\n{'family':<14}{'vertical':<34}{'our recall':>12}{'best comp.':>14}")
    fam_rows = {}
    for fam in sorted(by_fam):
        ours_r = float(np.mean(by_fam[fam][ours])) if by_fam[fam][ours] else float("nan")
        comp_r = max((float(np.mean(by_fam[fam][c])) for c in competitors if by_fam[fam][c]),
                      default=float("nan"))
        fam_rows[fam] = {"vertical": VERTICAL.get(fam, "?"), "n_pairs": len(by_fam[fam][ours]),
                          "ours_recall": round(ours_r, 3), "best_competitor_recall": round(comp_r, 3)}
        print(f"{fam:<14}{VERTICAL.get(fam,'?'):<34}{ours_r:>12.3f}{comp_r:>14.3f}")

    recall_win = (recall_stat["ci95"] is not None and recall_stat["delta"] is not None
                  and recall_stat["delta"] > 0 and recall_stat["ci95"][0] > 0
                  and recall_stat["p"] is not None and recall_stat["p"] < 0.05)
    usable_win = (usable_stat["p_exact_mcnemar"] is not None
                  and usable_stat["p_exact_mcnemar"] < 0.05
                  and usable_stat["ours_only"] > usable_stat["competitor_only"])
    if recall_win and usable_win:
        verdict, note = "MULTITENANT-TRANSFER-CONFIRMED", (
            "The transfer advantage also holds between tenants of one type, not only "
            "between very different domains. This directly supports the SaaS setting.")
    elif recall_win or usable_win:
        verdict, note = "PARTIAL", (
            "Only one of the two mandatory axes is significant, as in Gate B. "
            "The judgement is cautious.")
    else:
        verdict, note = "NO-ADVANTAGE-WITHIN-TENANTS", (
            "There is no advantage between tenants of the same type: the Gate B win apparently "
            "rested on domain heterogeneity and does not reproduce in the SaaS setting.")
    print(f"\nVERDICT Gate E: {verdict}\n  {note}")

    payload = {
        "benchmark": "Gate E: tenant->tenant threshold transfer within one system type (SaaS setting)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregistration": prereg,
        "n_scored_pairs": len(scored),
        "summary": summary,
        "comparison": {"n_paired_pairs": len(idx), "best_drift_competitor": best,
                        "fa_drift_ours_minus_best": drift_stat,
                        "event_recall_ours_minus_best": recall_stat,
                        "usable_share_mcnemar_ours_vs_best": usable_stat},
        "per_family": fam_rows,
        "verdict": verdict,
        "notes": note,
        "per_pair": scored,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
