#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""WAVE 2: recheck of L-CONFORMAL and STATE/L2 and their first records.

Before 2026-09-13 neither law had a record in docs/proofs/hist. The recheck with the production modules
(qwc_v3/conformal.py, qwc_v3/state.py) on the local panel changed the wording of both, so the records follow the new
measurements and are not copied from old notes.

Panel: specs/calibration/BTCUSDT_1h_calib.csv + data/research/*_1d.csv and *_4h.csv, only series with >= 2000 bars.

Run: PYTHONPATH=src/python python scripts/research/vol/w2_conformal_state_recheck.py
"""
from __future__ import annotations

import csv
import json
import math
import pathlib

import numpy as np

from neozork.qwc_v3.conformal import diagnose as conformal_diagnose
from neozork.qwc_v3.readout import generic_block_readout
from neozork.qwc_v3.state import diagnose as state_diagnose

BASE = pathlib.Path(__file__).resolve().parents[3]
HIST = BASE / "docs" / "proofs" / "hist"
ASOF = "2026-09-13"
COPYRIGHT = "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."
MIN_BARS = 2000


def panel():
    files = [BASE / "specs/calibration/BTCUSDT_1h_calib.csv"]
    files += sorted((BASE / "data/research").glob("*_1d.csv"))
    files += sorted((BASE / "data/research").glob("*_4h.csv"))
    for f in files:
        rows = list(csv.DictReader(open(f)))
        try:
            d = {k: np.array([float(r[k]) for r in rows]) for k in ("open", "high", "low", "close")}
        except (KeyError, ValueError):
            continue
        ok = np.all([np.isfinite(v) & (v > 0) for v in d.values()], axis=0)
        d = {k: v[ok] for k, v in d.items()}
        if len(d["close"]) >= MIN_BARS:
            yield f.stem, d


def rnd(v, k=4):
    return round(float(v), k) if v is not None and math.isfinite(v) else None


def main():
    conf_rows, state_rows = {}, {}
    for name, d in panel():
        c = conformal_diagnose(np.log(d["close"]))
        conf_rows[name] = {
            "n_bars": len(d["close"]),
            "split_coverage": {str(s.horizon): rnd(s.coverage) for s in c.split},
            "split_p_below": {str(s.horizon): rnd(s.p_below_target) for s in c.split},
            "split_consistent": c.split_consistent,
            "aci_coverage": {str(a.horizon): rnd(a.coverage) for a in c.adaptive},
            "aci_bound": {str(a.horizon): rnd(a.bound) for a in c.adaptive},
            "aci_bound_satisfied": all(a.bound_satisfied for a in c.adaptive
                                       if a.bound_satisfied is not None),
        }
        s = state_diagnose(d["open"], generic_block_readout(d["open"], d["high"], d["low"], d["close"]))
        if s.lamperti_consistent is not None:
            state_rows[name] = {
                "legs": s.pairs[0].n,
                "ratio": {f"{p.a1}-{p.a2}": rnd(p.ratio, 3) for p in s.pairs},
                "consistent": s.lamperti_consistent,
                "deviation": s.deviation,
            }
        print(f"{name:<24} split={conf_rows[name]['split_consistent']!s:<5} "
              f"aci={conf_rows[name]['aci_bound_satisfied']!s:<5} "
              f"state={state_rows.get(name, {}).get('consistent')}")

    n_conf = len(conf_rows)
    split_held = sorted(k for k, v in conf_rows.items() if v["split_consistent"])
    split_failed = sorted(k for k, v in conf_rows.items() if v["split_consistent"] is False)
    aci_held = sum(v["aci_bound_satisfied"] for v in conf_rows.values())
    # range only where the bound of the theorem is informative (<= 0.10); on short
    # series with few non-overlapping points it is empty and guarantees nothing
    aci_cov = [v["aci_coverage"][h] for v in conf_rows.values() for h in v["aci_coverage"]
               if v["aci_coverage"][h] is not None and v["aci_bound"][h] is not None
               and v["aci_bound"][h] <= 0.10]

    conformal = {
        "law": "L-CONFORMAL",
        "mode": "HIST",
        "asof": ASOF,
        "statistic": {
            "name": "coverage_of_nonoverlapping_conformal_corridor",
            "target": 0.75,
            "horizons": [1, 4, 8],
            "series": n_conf,
            "split_guarantee_held": len(split_held),
            "split_guarantee_failed": split_failed,
            "aci_bound_held": aci_held,
            "aci_coverage_range_where_bound_le_0.10": [rnd(min(aci_cov), 3), rnd(max(aci_cov), 3)],
            "per_series": conf_rows,
        },
        "bm_control": {"value": "iid t(4): split coverage 0.75±0.04 on all horizons; "
                                "regime shift (σ×2): split fails <0.6, ACI holds 0.75±0.02 "
                                "(tests/python/test_qwc_v3_conformal_state.py)"},
        "verdict": "CONDITIONAL" if split_failed else "PASS",
        "status": "proven-correctness",
        "n": n_conf,
        "notes": (
            f"First proof record for L-CONFORMAL (earlier results lived only in research docs). "
            f"Split-conformal on non-overlapping increments held on {len(split_held)}/{n_conf} series; "
            f"it FAILED on {', '.join(split_failed) or 'none'} — long non-stationary histories where "
            f"calibration on the first half does not transfer to the second. The earlier '9/9 held' "
            f"was measured on 3 crypto series over 20000 hourly bars and does not generalise; it also "
            f"counted 0.746 as held by eye. Coverage is now tested against sampling noise "
            f"(var = a(1-a)(1/n_cal+1/n_test)). Adaptive conformal (ACI, Gibbs-Candes 2021, UNCLAMPED) "
            f"satisfied its long-run bound on {aci_held}/{n_conf} series, coverage "
            f"{min(aci_cov):.3f}-{max(aci_cov):.3f} wherever the bound is informative (<= 0.10): the distribution-free guarantee under dependence "
            f"is ACI, not split. The earlier ACI failure (0.54-0.80) came from clamping alpha_t to "
            f"(0,1). This is a CORRECTNESS property, not an edge: interval efficiency is PARITY with "
            f"EWMA (L-EFFICIENCY, corrected)."
        ),
        "copyright": COPYRIGHT,
    }

    n_state = len(state_rows)
    st_held = sorted(k for k, v in state_rows.items() if v["consistent"])
    st_failed = {k: v["deviation"] for k, v in state_rows.items() if not v["consistent"]}
    state = {
        "law": "STATE-L2",
        "mode": "HIST",
        "asof": ASOF,
        "statistic": {
            "name": "lamperti_ratio_sum_W1W2_over_sum_W1sq",
            "prediction": 1.0,
            "pairs": ["1-3", "1-5", "1-9", "2-5", "3-9", "5-9"],
            "ci": "bootstrap, Bonferroni over 6 pairs",
            "series": n_state,
            "consistent": len(st_held),
            "violated": st_failed,
            "per_series": state_rows,
        },
        "bm_control": {"value": "BM, iid t(3), GARCH(1,1): consistent; AR(1) increments 0.2: "
                                "momentum; OU level 0.9: mean-reversion "
                                "(tests/python/test_qwc_v3_conformal_state.py)"},
        "verdict": "CORRECTED",
        "status": "corollary-of-A1",
        "n": n_state,
        "notes": (
            "First proof record for STATE/L2. The 2026-07-14 check compared a sign-FOLDED correlation "
            "with the unfolded Lamperti prediction sqrt(A1/A2). For the folded pair the Brownian "
            "correlation is sqrt(A1(1-2/pi)/(A2-2A1/pi)) — this alone closes ~63% of the '40-70% gap' "
            "previously attributed to barrier censoring, so the '57% closed by the absorbing barrier' "
            "figure is NOT confirmed (that simulation used the unfolded quantity). Two more defects: "
            "ATR taken at two different ages attenuates the correlation even on pure BM (0.361 vs "
            "0.392), and folded Pearson correlation depends on the tails (iid t(3) sits 0.06-0.10 "
            "above the Gaussian formula). Robust restatement: sqrt(A1/A2) is equivalent to "
            "Cov(W1,W2)=Var W1 plus linear variance, and R = sum W1W2 / sum W1^2 = 1 for ANY "
            "finite-variance martingale. Measured on the public block anchor with scale known at "
            f"the anchor: consistent on {len(st_held)}/{n_state} series; violated on "
            f"{', '.join(f'{k} ({v})' for k, v in st_failed.items()) or 'none'}. STATE/L2 is "
            "therefore a COROLLARY of A1 (L-MART) and linear variance (L-THERM), not an independent "
            "law. Its non-trivial engine-specific part (censoring by the ±kappa threshold on v2 legs) "
            "remains unquantified. As a refusal gatekeeper it is REFUTED (H7)."
        ),
        "copyright": COPYRIGHT,
    }

    for rec in (conformal, state):
        path = HIST / f"{rec['law']}.json"
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("recorded:", path.relative_to(BASE))


if __name__ == "__main__":
    main()
