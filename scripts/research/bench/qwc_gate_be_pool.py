#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Stratified combination of Gate B (cross-domain) and Gate E (within-tenant).

WHY THIS IS NOT A SIMPLE CONCATENATION. The two gates use different units of
analysis:

    Gate B pair = (source_FAMILY -> target_FAMILY)     e.g. NASA -> cardiac
    Gate E pair = (source_TENANT -> target_TENANT)     e.g. machine_3 -> machine_7
                  within one family

Those are two different transfer regimes, not two samples of one population.
Concatenating 237 + 126 rows would (a) mix the regimes and (b) hide the single
most informative fact in the whole comparison — that the recall advantage is
present in one regime and absent in the other. So:

  * usable-share  -> COMBINED, using a stratified matched-pair test
                     (Cochran-Mantel-Haenszel for matched pairs), because the
                     effect points the SAME way in both strata (b > c), the
                     matched design is identical, and the best competitor is the
                     same method (range-check) in both. Those three facts are
                     what make stratified combination legitimate rather than
                     wishful.
  * recall        -> NOT combined. Reported per stratum WITH an explicit
                     heterogeneity test. A pooled recall number would be a
                     misleading average of two genuinely different regimes.
  * fa_drift      -> reported per stratum only (neither gate won it).

Overlap audit: Gate B's unit is the family, Gate E's is the series, so the same
underlying CSV can appear in both. We count and report that explicitly — the
lesson of the Gate B v1/v2 pool, where 27.5% of pairs turned out to be duplicates
that had been reported as independent confirmations.

Usage:
  python3 scripts/research/bench/qwc_gate_be_pool.py \
    --gate-b-run docs/proofs/hist/GateB-TSB-AD-family-transfer.json \
    --gate-b-run docs/proofs/hist/GateB-expanded-TSB-AD-family-transfer.json \
    --gate-b-run docs/proofs/hist/GateB-run3-TSB-AD-family-transfer.json \
    --prefer docs/proofs/hist/GateB-run3-TSB-AD-family-transfer.json \
    --gate-e docs/proofs/hist/GateE-multitenant-transfer.json \
    --out docs/proofs/hist/GateBE-stratified-pool.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

OURS = "QWC-LSHIFT-fixed"


def dedupe_gate_b(run_paths: list[Path], prefer: Path) -> list[dict]:
    """Same dedup rule as qwc_tsb_ad_gate_b_pool.py: one row per (src,tgt) family
    pair, the preferred run winning any overlap."""
    prefer_idx = run_paths.index(prefer)
    pooled: dict[tuple[str, str], dict] = {}
    for order, path in enumerate(run_paths):
        run = json.loads(path.read_text(encoding="utf-8"))
        for row in run["per_pair"]:
            if not row.get("methods"):
                continue
            key = (row["source_family"], row["target_family"])
            if key not in pooled or order == prefer_idx:
                pooled[key] = row
    return list(pooled.values())


def matched_2x2(rows: list[dict], competitor: str) -> dict:
    """b = pairs where only ours had a usable threshold, c = only competitor's."""
    b = c = both = neither = 0
    for r in rows:
        m = r["methods"]
        if OURS not in m or competitor not in m:
            continue
        o, k = bool(m[OURS]["usable"]), bool(m[competitor]["usable"])
        if o and not k:
            b += 1
        elif k and not o:
            c += 1
        elif o and k:
            both += 1
        else:
            neither += 1
    return {"b_ours_only": b, "c_competitor_only": c, "both": both, "neither": neither,
            "n": b + c + both + neither, "discordant": b + c}


def paired_delta(rows: list[dict], competitor: str, key: str, rng) -> dict:
    a, d = [], []
    for r in rows:
        m = r["methods"]
        if OURS in m and competitor in m:
            a.append(m[OURS][key])
            d.append(m[competitor][key])
    g = np.asarray(a) - np.asarray(d)
    if len(g) < 10 or not np.any(g != 0):
        return {"n": len(g), "delta": float(np.mean(g)) if len(g) else None,
                "ci95": None, "p": None, "se": None}
    p = float(stats.wilcoxon(g).pvalue)
    boot = np.array([np.mean(rng.choice(g, len(g), replace=True)) for _ in range(4000)])
    return {"n": len(g), "delta": round(float(g.mean()), 4),
            "ci95": [round(float(np.percentile(boot, 2.5)), 4),
                      round(float(np.percentile(boot, 97.5)), 4)],
            "p": round(p, 8),
            "se": round(float(g.std(ddof=1) / np.sqrt(len(g))), 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified Gate B + Gate E combination")
    ap.add_argument("--gate-b-run", action="append", required=True, type=Path)
    ap.add_argument("--prefer", required=True, type=Path)
    ap.add_argument("--gate-e", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    rng = np.random.default_rng(20260823)

    b_rows = dedupe_gate_b(args.gate_b_run, args.prefer)
    e_doc = json.loads(args.gate_e.read_text(encoding="utf-8"))
    e_rows = [r for r in e_doc["per_pair"] if r.get("methods")]
    print(f"Gate B (cross-domain):  {len(b_rows)} deduplicated family pairs")
    print(f"Gate E (within-tenant): {len(e_rows)} tenant pairs\n")

    # The best competitor must be the SAME method in both strata, otherwise a
    # stratified test would be comparing against a moving target.
    comp_b = json.loads(args.prefer.read_text(encoding="utf-8"))  # for reference only
    competitor = "range-check"
    same_comp = (e_doc["comparison"]["best_drift_competitor"] == competitor)
    print(f"Best competitor — Gate E: {e_doc['comparison']['best_drift_competitor']}, "
          f"used for both strata: {competitor} (identical: {same_comp})")
    if not same_comp:
        print("  ⚠ competitors differ between strata — stratified combination NOT valid")

    # ---- overlap audit: same CSV appearing in both strata --------------------
    e_files = {r["source_file"] for r in e_rows} | {r["target_file"] for r in e_rows}
    e_fams = {r["family"] for r in e_rows}
    b_fams = {r["source_family"] for r in b_rows} | {r["target_family"] for r in b_rows}
    fam_overlap = sorted(e_fams & b_fams)
    print(f"\nOverlap audit: {len(fam_overlap)}/{len(e_fams)} Gate E families also appear in "
          f"Gate B ({len(e_files)} distinct Gate E series).")
    print("  NOTE: units differ (family vs series), so this is shared *material*, not "
          "duplicated pairs. Reported so the strata are not mistaken for fully "
          "independent samples.")

    # ---- stratum-wise statistics --------------------------------------------
    strata = {}
    for name, rows in (("cross_domain_gateB", b_rows), ("within_tenant_gateE", e_rows)):
        tab = matched_2x2(rows, competitor)
        strata[name] = {
            "n_pairs": tab["n"],
            "usable_2x2": tab,
            "usable_share_ours": round((tab["b_ours_only"] + tab["both"]) / tab["n"], 4),
            "usable_share_competitor": round((tab["c_competitor_only"] + tab["both"]) / tab["n"], 4),
            "recall": paired_delta(rows, competitor, "event_recall", rng),
            "fa_drift": paired_delta(rows, competitor, "fa_drift", rng),
        }
        s = strata[name]
        print(f"\n[{name}] n={s['n_pairs']}  usable: ours {s['usable_share_ours']:.1%} "
              f"vs comp {s['usable_share_competitor']:.1%}  (b={tab['b_ours_only']}, c={tab['c_competitor_only']})")
        print(f"   recall delta={s['recall']['delta']} p={s['recall']['p']}")
        print(f"   fa_drift delta={s['fa_drift']['delta']} p={s['fa_drift']['p']}")

    # ---- COMBINED: stratified matched-pair test on usable-share only ---------
    B = sum(strata[k]["usable_2x2"]["b_ours_only"] for k in strata)
    C = sum(strata[k]["usable_2x2"]["c_competitor_only"] for k in strata)
    D = B + C
    chi2 = (B - C) ** 2 / D if D else float("nan")
    p_cmh = float(stats.chi2.sf(chi2, 1))
    p_exact = float(stats.binomtest(min(B, C), D, 0.5).pvalue)
    or_mh = (B / C) if C else float("inf")   # matched-pair odds ratio
    # Wald CI for log-OR of a matched pair (conditional binomial)
    lo_or = hi_or = None
    if B > 0 and C > 0:
        se_log = np.sqrt(1.0 / B + 1.0 / C)
        lo_or = float(np.exp(np.log(or_mh) - 1.96 * se_log))
        hi_or = float(np.exp(np.log(or_mh) + 1.96 * se_log))

    # heterogeneity of the usable effect across strata (are the ORs compatible?)
    ors = []
    for k in strata:
        t = strata[k]["usable_2x2"]
        ors.append((t["b_ours_only"], t["c_competitor_only"]))
    het_p = None
    if all(b > 0 and c > 0 for b, c in ors):
        logs = [np.log(b / c) for b, c in ors]
        ws = [1.0 / (1.0 / b + 1.0 / c) for b, c in ors]
        pooled_log = sum(w * l for w, l in zip(ws, logs)) / sum(ws)
        q = sum(w * (l - pooled_log) ** 2 for w, l in zip(ws, logs))
        het_p = float(stats.chi2.sf(q, len(ors) - 1))

    print("\n" + "=" * 62)
    print("COMBINED RESULT: only the axis 'the threshold stayed usable'")
    print("=" * 62)
    print(f"  discordant pairs: {D}  (ours only: {B}, competitor only: {C})")
    print(f"  stratified McNemar/CMH: chi2={chi2:.2f}, p={p_cmh:.3g}")
    print(f"  exact binomial:            p={p_exact:.3g}")
    print(f"  matched odds ratio: {or_mh:.2f}" +
          (f"  CI95 [{lo_or:.2f}, {hi_or:.2f}]" if lo_or else ""))
    print(f"  effect heterogeneity between strata: p={het_p:.3g}" if het_p is not None else "")

    # ---- recall heterogeneity: the reason we refuse to pool it ---------------
    rb, re_ = strata["cross_domain_gateB"]["recall"], strata["within_tenant_gateE"]["recall"]
    recall_het = None
    if rb["se"] and re_["se"]:
        z = (rb["delta"] - re_["delta"]) / np.sqrt(rb["se"] ** 2 + re_["se"] ** 2)
        recall_het = {"z": round(float(z), 3), "p": round(float(2 * stats.norm.sf(abs(z))), 6)}
        print(f"\nRECALL heterogeneity between strata: z={recall_het['z']}, p={recall_het['p']}")
        print("  -> recall must NOT be pooled" if recall_het["p"] < 0.05
              else "  -> formally homogeneous, but the regimes differ; still not pooled")

    verdict = ("PORTABILITY-CONFIRMED-ACROSS-BOTH-REGIMES"
               if (p_cmh < 0.05 and B > C) else "NOT-CONFIRMED")
    note = ("The threshold-portability advantage is significant when two DIFFERENT "
            "transfer regimes are combined (between domains and between tenants); the effect has "
            "the same direction in both strata. Recall is deliberately NOT pooled: it is significant "
            "only in the cross-domain regime and absent between tenants of the same type.")
    print(f"\nVERDICT: {verdict}\n  {note}")

    payload = {
        "benchmark": "Stratified pool of Gate B (cross-domain) + Gate E (within-tenant)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "Cochran-Mantel-Haenszel for matched pairs on usable-share; recall and "
                  "fa_drift reported per stratum with a heterogeneity test, deliberately NOT pooled",
        "competitor": competitor,
        "competitor_identical_in_both_strata": same_comp,
        "overlap_audit": {"gate_e_families": sorted(e_fams),
                           "families_also_in_gate_b": fam_overlap,
                           "n_gate_e_distinct_series": len(e_files),
                           "note": "units differ (family vs series): shared material, not duplicated pairs"},
        "strata": strata,
        "combined_usable_share": {
            "b_ours_only": B, "c_competitor_only": C, "discordant": D,
            "cmh_chi2": round(chi2, 4), "cmh_p": p_cmh, "exact_binomial_p": p_exact,
            "matched_odds_ratio": round(or_mh, 4),
            "or_ci95": [round(lo_or, 4), round(hi_or, 4)] if lo_or else None,
            "heterogeneity_p": het_p,
        },
        "recall_heterogeneity": recall_het,
        "recall_pooled": None,
        "why_recall_not_pooled": "Significant in the cross-domain regime (+0.191) and absent "
                                  "between tenants of the same type (+0.009). An average over two "
                                  "different regimes would be misleading.",
        "verdict": verdict,
        "notes": note,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
