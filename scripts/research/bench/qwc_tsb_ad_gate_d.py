#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate D: can the QWC shape statistic predict, WITHOUT labels, that somebody
else's deployed model has stopped being valid on new data?

This tests the generalisation of Gate C's finding. Gate C showed QWC can foresee
that ITS OWN transferred threshold will fail. Gate D asks the commercially much
larger question: given an ordinary forecasting model trained on source data and
deployed on a different data source, does the QWC statistic predict the model's
actual performance collapse better than the standard drift detectors (PSI, KS)?

Honest design decisions, made to avoid the H1 -> H1-real trap that already cost
this project one whole direction:

  * NO synthetic drift. Domain shift is real: source and target are two DIFFERENT
    independently-curated TSB-AD source families (NASA telemetry vs cardiac
    signals vs industrial water treatment vs Alibaba server metrics, ...).
  * The deployed model is deliberately ordinary (ridge on lag features) and is
    given the standard preprocessing a competent practitioner would use:
    per-series standardisation using ONLY the causal calibration prefix. This
    means trivial scale drift is already handled by preprocessing — what remains
    and actually breaks the model is SHAPE/dynamics drift. That is the hard
    version of the test, not the flattering one.
  * Performance is measured with a scale-free skill score against a persistence
    baseline, so families with different variances stay comparable.
  * Competitors get the same data the model sees (standardised by source stats),
    i.e. the realistic deployment view. No strawman.
  * A mechanism control is included: `raw-wasserstein` is the SAME distance
    without QWC's self-normalisation. If QWC wins but raw-W does not, the win is
    attributable to the dimensionless construction — the mechanism we actually
    claim — and not to "Wasserstein is a good distance".

Ground truth (labels/future values) is used ONLY to score how well each detector
predicted degradation. No detector ever sees it.

Preregistration: pairs and the win criterion are fixed from SEED before any
number is computed, and written to disk next to the result.

Usage:
  python3 scripts/research/bench/qwc_tsb_ad_gate_d.py \
    --tsb-root /tmp/TSB-AD --dataset-dir /tmp/TSB-AD-U-data/TSB-AD-U \
    --out docs/proofs/hist/GateD-model-validity-signal.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwc_tsb_ad_gate_b as gate_b  # noqa: E402  (reuse the identical catalog/loading code)

SEED = 20260821          # fixed before a single Gate D number existed
N_PAIRS = 120            # preregistered (source_family, target_family) pairs
N_LAGS = 8               # ridge feature order — ordinary, not tuned per pair
RIDGE_ALPHA = 1.0
CALIB_POINTS = 3000      # source calibration/train window
TARGET_POINTS = 3000     # target deployment window
SERIES_PER_FAMILY = 2
PSI_BINS = 10


# ─────────────────────────── the deployed model (deliberately ordinary) ───────

def _lag_matrix(x: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    rows = len(x) - p
    X = np.empty((rows, p))
    for i in range(p):
        X[:, i] = x[i:i + rows]
    return X, x[p:]


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + alpha * np.eye(Xb.shape[1])
    return np.linalg.solve(A, Xb.T @ y)


def _skill(x: np.ndarray, w: np.ndarray, p: int) -> float | None:
    """Scale-free skill vs a persistence forecast. <=0 means the model is
    no better than 'tomorrow equals today' — i.e. operationally worthless."""
    if len(x) < p + 50:
        return None
    X, y = _lag_matrix(x, p)
    pred = np.hstack([X, np.ones((len(X), 1))]) @ w
    mse_model = float(np.mean((y - pred) ** 2))
    mse_persist = float(np.mean((y - X[:, -1]) ** 2))
    if not np.isfinite(mse_model) or mse_persist <= 0:
        return None
    return 1.0 - mse_model / mse_persist


# ─────────────────────────── drift detectors (label-free) ────────────────────

def _norm_self(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-12)


def det_qwc(src: np.ndarray, tgt: np.ndarray) -> float:
    """QWC: each side normalised to ITS OWN scale -> pure shape difference,
    dimensionless by construction. This is the property under test."""
    return float(stats.wasserstein_distance(_norm_self(src), _norm_self(tgt)))


def det_raw_wasserstein(src: np.ndarray, tgt: np.ndarray) -> float:
    """Mechanism control: same distance, NO self-normalisation. Confounds scale
    with shape, exactly like a scale-bound statistic does."""
    return float(stats.wasserstein_distance(src, tgt))


def det_psi(src: np.ndarray, tgt: np.ndarray, bins: int = PSI_BINS) -> float:
    """Population Stability Index — the industry-standard drift metric."""
    edges = np.quantile(src, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(src, bins=edges)[0].astype(float)
    q = np.histogram(tgt, bins=edges)[0].astype(float)
    p = np.clip(p / max(p.sum(), 1), 1e-6, None)
    q = np.clip(q / max(q.sum(), 1), 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def det_ks(src: np.ndarray, tgt: np.ndarray) -> float:
    return float(stats.ks_2samp(src, tgt).statistic)


DETECTORS = {
    "QWC-shape": det_qwc,
    "PSI": det_psi,
    "KS": det_ks,
    "raw-wasserstein": det_raw_wasserstein,
}
OURS = "QWC-shape"
COMPETITORS = ["PSI", "KS"]          # the real standards we must beat
CONTROL = "raw-wasserstein"          # mechanism control, not a competitor


def _window(row: dict, n: int) -> np.ndarray | None:
    values, _labels = gate_b._read_series(row["path"])
    tr = min(row["tr"], len(values))
    if tr < N_LAGS + 200:
        return None
    seg = values[max(0, tr - n):tr]
    seg = seg[np.isfinite(seg)]
    if len(seg) < N_LAGS + 200 or seg.std() < 1e-12:
        return None
    return seg


def main() -> None:
    global SEED, N_PAIRS
    parser = argparse.ArgumentParser(description="Gate D: label-free prediction of foreign-model invalidity")
    parser.add_argument("--tsb-root", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS)
    args = parser.parse_args()
    SEED, N_PAIRS = args.seed, args.n_pairs

    file_list = args.tsb_root / "Datasets" / "File_List" / "TSB-AD-U-Eva.csv"
    with file_list.open(newline="", encoding="utf-8") as handle:
        names = [r["file_name"] for r in csv.DictReader(handle) if r.get("file_name")]
    by_family = gate_b._catalog(args.dataset_dir, names)
    families = sorted(by_family)
    print(f"Gate D: {len(families)} source families available\n")

    rng = np.random.default_rng(SEED)

    # ---- Step 1: preregister pairs + win criterion BEFORE any scoring ---------
    all_pairs = [(s, t) for s in families for t in families if s != t]
    rng.shuffle(all_pairs)
    pairs = all_pairs[:N_PAIRS]
    prereg = {
        "seed": SEED,
        "n_pairs": len(pairs),
        "pairs": [{"source_family": s, "target_family": t} for s, t in pairs],
        "hypothesis": "The QWC self-normalised shape distance predicts real degradation of a "
                      "deployed forecasting model, measured across genuinely different data "
                      "sources, better than PSI and KS.",
        "primary_metric": "Spearman correlation between detector score and actual skill drop",
        "win_criterion": "QWC's Spearman rho exceeds BOTH PSI's and KS's, and the bootstrap "
                         "95% CI of each difference excludes zero.",
        "mechanism_control": "raw-wasserstein (same distance, no self-normalisation): if QWC wins "
                             "and this does not, the advantage is attributable to dimensionless "
                             "construction rather than to the choice of distance.",
        "no_synthetic_drift": True,
    }
    prereg_path = args.out.parent / "gate_d_preregistration.json"
    prereg_path.parent.mkdir(parents=True, exist_ok=True)
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Preregistered {len(pairs)} pairs -> {prereg_path}\n")

    # ---- Step 2: cache per-family windows (independent of pair count) ---------
    cache: dict[str, list[np.ndarray]] = {}
    needed = {f for p in pairs for f in p}
    started = time.perf_counter()
    for fam in sorted(needed):
        rows = sorted(by_family[fam], key=lambda r: -r["tr"])[:SERIES_PER_FAMILY]
        segs = []
        for row in rows:
            seg = _window(row, max(CALIB_POINTS, TARGET_POINTS))
            if seg is not None:
                segs.append(seg)
        if segs:
            cache[fam] = segs
    print(f"Windows cached for {len(cache)} families in {time.perf_counter()-started:.0f}s\n")

    # ---- Step 3: per pair — train on source, deploy on target, score detectors
    rows_out = []
    for src, tgt in pairs:
        if src not in cache or tgt not in cache:
            continue
        s_raw = cache[src][0][:CALIB_POINTS]
        t_raw = cache[tgt][-1][:TARGET_POINTS]
        if len(s_raw) < N_LAGS + 400 or len(t_raw) < N_LAGS + 200:
            continue

        # Standard practice: standardise using ONLY the causal source calibration
        # stats. Trivial scale drift is therefore already handled upstream.
        mu, sd = s_raw[:len(s_raw) // 2].mean(), s_raw[:len(s_raw) // 2].std() + 1e-12
        s_std = (s_raw - mu) / sd
        t_std = (t_raw - mu) / sd

        train, holdout = s_std[:len(s_std) // 2], s_std[len(s_std) // 2:]
        Xtr, ytr = _lag_matrix(train, N_LAGS)
        if len(Xtr) < 100:
            continue
        w = _fit_ridge(Xtr, ytr, RIDGE_ALPHA)

        skill_src = _skill(holdout, w, N_LAGS)      # model on its own kind of data
        skill_tgt = _skill(t_std, w, N_LAGS)        # model deployed elsewhere
        if skill_src is None or skill_tgt is None:
            continue
        degradation = float(skill_src - skill_tgt)  # ground truth, detectors never see it

        scores = {name: float(fn(s_std, t_std)) for name, fn in DETECTORS.items()}
        rows_out.append({
            "source_family": src, "target_family": tgt,
            "skill_source": round(skill_src, 4), "skill_target": round(skill_tgt, 4),
            "degradation": round(degradation, 4),
            "target_model_worthless": bool(skill_tgt <= 0.0),
            "detector_scores": {k: round(v, 6) for k, v in scores.items()},
        })

    print(f"Scored pairs: {len(rows_out)}")
    if len(rows_out) < 20:
        print("Too few usable pairs — aborting with INSUFFICIENT-DATA.")
        args.out.write_text(json.dumps({"verdict": "INSUFFICIENT-DATA", "n": len(rows_out)},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
        return

    degr = np.array([r["degradation"] for r in rows_out])
    worthless = np.array([r["target_model_worthless"] for r in rows_out])
    print(f"  median real skill drop: {np.median(degr):.3f}")
    print(f"  pairs where deployed model became worthless (skill<=0): "
          f"{int(worthless.sum())}/{len(worthless)}\n")

    # ---- Step 4: how well did each detector predict the real degradation? -----
    results = {}
    for name in DETECTORS:
        sc = np.array([r["detector_scores"][name] for r in rows_out])
        rho, p_rho = stats.spearmanr(sc, degr)
        # AUC for flagging the pairs where the model actually became worthless
        auc = None
        if 0 < worthless.sum() < len(worthless):
            pos, neg = sc[worthless], sc[~worthless]
            auc = float(np.mean((pos[:, None] > neg[None, :]).astype(float)
                                 + 0.5 * (pos[:, None] == neg[None, :])))
        results[name] = {"spearman_rho": round(float(rho), 4),
                          "spearman_p": float(f"{p_rho:.3g}"),
                          "auc_worthless": round(auc, 4) if auc is not None else None}
        print(f"  {name:18s} rho={rho:+.3f} (p={p_rho:.3g})"
              + (f"  AUC_worthless={auc:.3f}" if auc is not None else ""))

    # ---- Step 5: paired bootstrap on the rho DIFFERENCE vs each competitor ----
    def rho_diff_ci(a_name: str, b_name: str) -> dict:
        a = np.array([r["detector_scores"][a_name] for r in rows_out])
        b = np.array([r["detector_scores"][b_name] for r in rows_out])
        boot = []
        n = len(degr)
        for _ in range(4000):
            idx = rng.choice(n, n, replace=True)
            if len(np.unique(degr[idx])) < 3:
                continue
            ra = stats.spearmanr(a[idx], degr[idx]).statistic
            rb = stats.spearmanr(b[idx], degr[idx]).statistic
            if np.isfinite(ra) and np.isfinite(rb):
                boot.append(ra - rb)
        boot = np.array(boot)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {"delta_rho": round(float(np.mean(boot)), 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "excludes_zero": bool(lo > 0 or hi < 0)}

    comparisons = {c: rho_diff_ci(OURS, c) for c in COMPETITORS}
    control_cmp = rho_diff_ci(OURS, CONTROL)
    print(f"\n  {OURS} vs competitors (bootstrap on rho difference):")
    for c, v in comparisons.items():
        print(f"    vs {c:6s} delta_rho={v['delta_rho']:+.3f} CI95={v['ci95']} "
              f"{'SIGNIFICANT' if v['excludes_zero'] else 'not significant'}")
    print(f"  mechanism control vs {CONTROL}: delta_rho={control_cmp['delta_rho']:+.3f} "
          f"CI95={control_cmp['ci95']} {'SIGNIFICANT' if control_cmp['excludes_zero'] else 'not significant'}")

    beats_all = all(
        results[OURS]["spearman_rho"] > results[c]["spearman_rho"] and comparisons[c]["excludes_zero"]
        for c in COMPETITORS
    )
    if beats_all:
        verdict = "VALIDATOR-SIGNAL-WORKS"
        note = ("QWC's dimensionless shape distance predicts real degradation of an ordinary "
                "deployed model significantly better than both PSI and KS, on genuinely "
                "different data sources with no synthetic drift.")
    elif results[OURS]["spearman_rho"] > max(results[c]["spearman_rho"] for c in COMPETITORS):
        verdict = "DIRECTIONAL-ONLY"
        note = ("QWC ranks highest but at least one difference is not statistically significant — "
                "suggestive, NOT a claim.")
    else:
        verdict = "NO-ADVANTAGE"
        note = "QWC does not predict foreign-model degradation better than the standard detectors."
    print(f"\nVERDICT Gate D: {verdict}\n  {note}")

    payload = {
        "benchmark": "Gate D: label-free prediction that a deployed foreign model has become invalid",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregistration": prereg,
        "protocol": {"n_lags": N_LAGS, "ridge_alpha": RIDGE_ALPHA, "calib_points": CALIB_POINTS,
                      "target_points": TARGET_POINTS, "series_per_family": SERIES_PER_FAMILY,
                      "model": "ridge on lag features, per-series standardisation from causal source prefix",
                      "ground_truth": "skill vs persistence baseline; degradation = skill_source - skill_target"},
        "n_scored_pairs": len(rows_out),
        "n_pairs_model_became_worthless": int(worthless.sum()),
        "median_real_skill_drop": round(float(np.median(degr)), 4),
        "detectors": results,
        "comparisons_vs_competitors": comparisons,
        "mechanism_control": {CONTROL: control_cmp},
        "verdict": verdict,
        "notes": note,
        "per_pair": rows_out,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
