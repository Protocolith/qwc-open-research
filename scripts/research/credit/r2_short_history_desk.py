#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""R2: A NEW DESK WITH ALMOST NO HISTORY.

TASK. A bank opens a new credit activity with 250 days of history. The supervisor requires a TAIL-risk model at once and by the same
rules as for a book with twenty years of history. With 250 days there are 2-3 observations beyond 99%, and historical simulation,
FHS and EVT all estimate the SHAPE of the tail from these two or three points.

WHAT OUR LAW SUGGESTS. W2.1 and W2.2 indicated that after scaling the SHAPE transfers between series. Hence:
    SCALE comes from the new series: 250 days are enough for it;
    SHAPE is borrowed from OTHER credit series, because this is what is missing.

CLEAN DESIGN
  - the target series is COMPLETELY excluded from the donor pool (the whole series, not only the test part);
  - donors are used only for dates STRICTLY BEFORE the current day;
  - dates are aligned by calendar, no look-ahead;
  - upper bound: the same method with the FULL history;
  - PLACEBO DONOR: a pool of donors SHUFFLED in time. If the gain also appears here, it comes from sample size, not from shape.

Run: python scripts/research/credit/r2_short_history_desk.py
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import pathlib
import time

import numpy as np
from scipy import stats

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from r1_credit_var_es_vs_world import (  # noqa: E402
    ALPHAS, acerbi_z2, basel_zones, christoffersen, emp_qe, evt_qe,
    fit_garch, kupiec, pinball)

BASE = pathlib.Path(__file__).resolve().parents[3]
DATA = BASE / "data" / "research" / "credit"
OUT = BASE / "docs" / "proofs_r2_short_history.json"

RNG = np.random.default_rng(20260815)
SHORT = 250        # history of the new desk: one trading year
REFIT = 50
FULL = 750         # upper bound, 'waited three years'
MIN_TEST = 500


def load_dated() -> dict[str, tuple[list[str], np.ndarray]]:
    """Loss series with their dates, for a fair alignment of donors."""
    out = {}
    for f in sorted((DATA / "etf").glob("*.csv")):
        rows = list(csv.reader(open(f)))[1:]
        d = [r[0] for r in rows]
        c = np.array([float(r[4]) for r in rows], float)
        out["ETF:" + f.stem] = (d[1:], -np.diff(np.log(c)))
    for f in sorted((DATA / "excess").glob("*.csv")):
        rows = list(csv.reader(open(f)))[1:]
        d = [r[0] for r in rows]
        cr = np.array([float(r[1]) for r in rows], float)
        ts = np.array([float(r[2]) for r in rows], float)
        out["CSR:" + f.stem] = (d[1:], -(np.diff(np.log(cr)) - np.diff(np.log(ts))))
    return {k: v for k, v in out.items() if len(v[1]) >= SHORT + MIN_TEST}


def garch_short(x, win):
    """Conditional sigma and residuals, EVERYTHING estimated only from the window win."""
    n = len(x)
    sig = np.zeros(n)
    prm = fit_garch(x[:win])
    s2 = float(x[:win].var())
    for t in range(n):
        if t > win and (t - win) % REFIT == 0:
            prm = fit_garch(x[max(0, t - win):t])
        om, al, be, _ = prm
        sig[t] = math.sqrt(max(s2, 1e-18))
        s2 = om + al * x[t] * x[t] + be * s2
        if not np.isfinite(s2) or s2 <= 0:
            s2 = float(x[:t + 1].var()) if t > 10 else 1e-8
    return sig, x / np.maximum(sig, 1e-16)


ARMS = ["normal-short", "hs-short", "fhs-short", "evt-short",
        "qwc-donor", "qwc-donor-evt", "qwc-donor-deep", "donor-placebo",
        "fhs-FULL-reference"]


def main() -> None:
    panel = load_dated()
    names = list(panel)
    print("=== R2: A NEW DESK WITH A HISTORY OF 250 DAYS ===")
    print(f"series: {len(names)} |  history of the new desk: {SHORT} days  | "
          f"upper bound: {FULL} days")
    print("the scale comes from the own series; the shape is BORROWED from others, which the standard cannot do\n")

    # scaled residuals of each series by date: the donor base
    print("preparing the donor base...", flush=True)
    Z: dict[str, dict[str, float]] = {}
    ZS: dict[str, tuple[list[str], np.ndarray]] = {}
    t0 = time.time()
    for i, nm in enumerate(names, 1):
        d, x = panel[nm]
        _, z = garch_short(x, FULL)
        Z[nm] = dict(zip(d, z))
        ZS[nm] = (d, z)
        print(f"  {i}/{len(names)} {nm} ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 70, end="\r")

    res = {}
    for si, target in enumerate(names, 1):
        dates, x = panel[target]
        n = len(x)
        sig_s, z_s = garch_short(x, SHORT)
        sig_f, z_f = garch_short(x, FULL)
        idx = np.arange(FULL, n - 1)          # common test part for all arms
        if len(idx) < MIN_TEST:
            continue

        # -- donor pool: all series EXCEPT the target --
        # also exclude relatives (HYG and HYG_minus_IEI are one instrument)
        root = target.split(":")[1].split("_")[0]
        donors = [m for m in names
                  if m != target and m.split(":")[1].split("_")[0] != root]
        by_date: dict[str, list[float]] = {}
        for m in donors:
            for dd, zz in Z[m].items():
                by_date.setdefault(dd, []).append(float(zz))
        dsorted = sorted(by_date)
        flat_dates, flat_vals = [], []
        for dd in dsorted:
            for v in by_date[dd]:
                flat_dates.append(dd); flat_vals.append(v)
        flat_vals = np.asarray(flat_vals, float)
        # placebo: the same values SHUFFLED in time
        pl_vals = flat_vals.copy(); RNG.shuffle(pl_vals)

        V = {a: {al: np.full(len(idx), np.nan) for al in ALPHAS} for a in ARMS}
        E = {a: {al: np.full(len(idx), np.nan) for al in ALPHAS} for a in ARMS}

        for k, t in enumerate(idx):
            today = dates[t]
            hi = bisect.bisect_left(flat_dates, today)
            # POOL MATCHED BY AGE: from the donors we take exactly the same
            # period as the new desk has. This separates WIDTH
            # (many series) from DEPTH (long history); otherwise it is unclear
            # what helped.
            lo = bisect.bisect_left(flat_dates, dates[max(0, t - SHORT + 1)])
            zd = flat_vals[lo:hi]
            zp = pl_vals[lo:hi]
            zdeep = flat_vals[max(0, hi - 40000):hi]     # the same, but the whole history
            if len(zd) < 1000 or hi <= lo:
                continue

            sn, snf = sig_s[t + 1], sig_f[t + 1]
            ws = x[max(0, t - SHORT + 1):t + 1]
            zs = z_s[max(0, t - SHORT + 1):t + 1]
            zf = z_f[max(0, t - FULL + 1):t + 1]
            mu, sd = float(ws.mean()), float(ws.std())
            for al in ALPHAS:
                zn = stats.norm.ppf(al)
                V["normal-short"][al][k] = mu + sd * zn
                E["normal-short"][al][k] = mu + sd * stats.norm.pdf(zn) / (1 - al)
                V["hs-short"][al][k], E["hs-short"][al][k] = emp_qe(ws, al)
                q, e = emp_qe(zs, al)
                V["fhs-short"][al][k], E["fhs-short"][al][k] = sn * q, sn * e
                q, e = evt_qe(zs, al)
                V["evt-short"][al][k], E["evt-short"][al][k] = sn * q, sn * e
                # -- OURS: own scale, SHAPE borrowed from other series --
                q, e = emp_qe(zd, al)
                V["qwc-donor"][al][k], E["qwc-donor"][al][k] = sn * q, sn * e
                q, e = evt_qe(zd, al)
                V["qwc-donor-evt"][al][k], E["qwc-donor-evt"][al][k] = sn * q, sn * e
                q, e = emp_qe(zdeep, al)
                V["qwc-donor-deep"][al][k], E["qwc-donor-deep"][al][k] = sn * q, sn * e
                q, e = emp_qe(zp, al)
                V["donor-placebo"][al][k], E["donor-placebo"][al][k] = sn * q, sn * e
                # upper bound: full history of the OWN series
                q, e = emp_qe(zf, al)
                V["fhs-FULL-reference"][al][k] = snf * q
                E["fhs-FULL-reference"][al][k] = snf * e

        real = x[idx + 1]
        r = {"n_test": int(len(idx)), "donors": len(donors), "arms": {}}
        for a in ARMS:
            r["arms"][a] = {}
            for al in ALPHAS:
                v, e = V[a][al], E[a][al]
                ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
                if ok.sum() < 200:
                    continue
                vv, ee, rr = v[ok], e[ok], real[ok]
                b = (rr > vv).astype(int)
                d = {"breaches": int(b.sum()), "expected": round(len(b) * (1 - al), 1),
                     "kupiec_p": round(kupiec(int(b.sum()), len(b), al), 4),
                     "christoffersen_p": christoffersen(b),
                     "acerbi_z2": acerbi_z2(rr, vv, ee, al),
                     "pinball": pinball(rr, vv, al), "mean_es": float(np.mean(ee))}
                if al == 0.99:
                    d["basel"] = basel_zones(b)
                r["arms"][a][str(al)] = d
        res[target] = r
        print(f"[{si:2d}/{len(names)}] {target:22s} test={r['n_test']:5d} "
              f"donors={r['donors']:2d} ({time.time()-t0:.0f} s)")

    # -- summary --
    print("\n" + "═" * 100)
    print("SUMMARY: QUALITY OF THE RISK MODEL WITH A HISTORY OF 250 DAYS")
    print("═" * 100)
    summary = {}
    for al in ALPHAS:
        print(f"\n--- level {al:.1%} ───")
        print(f"{'method':<22}{'breach/exp':>15}{'Kupiec ok':>11}{'green':>10}"
              f"{'Z2 (ES)':>10}{'pinball':>12}{'mean ES':>10}")
        rows = []
        for a in ARMS:
            g = [res[s]["arms"][a][str(al)] for s in res if str(al) in res[s]["arms"][a]]
            if not g:
                continue
            br = np.mean([d["breaches"] for d in g]); ex = np.mean([d["expected"] for d in g])
            ku = np.mean([d["kupiec_p"] > 0.05 for d in g])
            gr = (np.mean([d.get("basel", {}).get("green", np.nan) for d in g])
                  if al == 0.99 else float("nan"))
            z2 = np.nanmean([d["acerbi_z2"] for d in g])
            pb = np.mean([d["pinball"] for d in g]); me = np.mean([d["mean_es"] for d in g])
            rows.append({"arm": a, "breaches": br, "expected": ex, "kupiec_ok": ku,
                         "basel_green": gr, "z2": z2, "pinball": pb, "mean_es": me,
                         "n_series": len(g)})
            print(f"{a:<22}{br:>8.1f}/{ex:<6.1f}{ku:>10.0%}"
                  f"{('—' if np.isnan(gr) else f'{gr:.0%}'):>10}{z2:>10.3f}"
                  f"{pb:>12.3e}{me:>10.5f}")
        summary[str(al)] = rows

    print("\n" + "═" * 100)
    print("DECISIVE COMPARISON (Wilcoxon over series, pinball)")
    print("═" * 100)
    verd = {}
    for ours in ("qwc-donor", "qwc-donor-evt"):
        for al in ALPHAS:
            print(f"\n── {ours} @ {al:.1%} ──")
            for c in ("donor-placebo", "fhs-short", "evt-short", "hs-short",
                      "normal-short", "qwc-donor-deep", "fhs-FULL-reference"):
                pairs = [(res[s]["arms"][ours][str(al)], res[s]["arms"][c][str(al)])
                         for s in res
                         if str(al) in res[s]["arms"].get(ours, {})
                         and str(al) in res[s]["arms"].get(c, {})]
                if len(pairs) < 5:
                    continue
                a1 = np.array([p[0]["pinball"] for p in pairs])
                a2 = np.array([p[1]["pinball"] for p in pairs])
                won = int(np.sum(a1 < a2))
                try:
                    pv = float(stats.wilcoxon(a1, a2).pvalue)
                except ValueError:
                    pv = float("nan")
                k1 = np.mean([p[0]["kupiec_p"] > 0.05 for p in pairs])
                k2 = np.mean([p[1]["kupiec_p"] > 0.05 for p in pairs])
                e1 = np.mean([p[0]["mean_es"] for p in pairs])
                e2 = np.mean([p[1]["mean_es"] for p in pairs])
                rel = float(np.mean((a2 - a1) / a2))
                sig_ = (pv == pv and pv < 0.05 and won > len(pairs) / 2)
                verd[f"{ours}|{c}|{al}"] = {
                    "series_won": won, "of": len(pairs),
                    "wilcoxon_p": None if pv != pv else pv,
                    "mean_rel_pinball_gain": rel,
                    "kupiec_ok_ours": float(k1), "kupiec_ok_them": float(k2),
                    "es_ratio": float(e1 / e2), "significant": bool(sig_)}
                print(f"{'★' if sig_ else ' '} against {c:<20} series {won:2d}/{len(pairs)} · "
                      f"pinball {rel:+.2%} (p={pv:.3g})  |  Kupiec ok {k1:.0%} against "
                      f"{k2:.0%} · ΔES {e1/e2-1:+.2%}")

    OUT.write_text(json.dumps(
        {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
         "question": "Can a credit desk with only 250 days of history get a "
                     "supervisory-grade tail model by BORROWING SHAPE from other "
                     "credit series, while estimating SCALE on its own data?",
         "purity": ["target series fully excluded from the donor pool",
                    "donors strictly date-before-today",
                    "placebo donor pool (time-shuffled) as decisive control",
                    "fhs-FULL-reference = what you would get after 3 years"],
         "config": {"short_history": SHORT, "full_reference": FULL,
                    "refit": REFIT, "alphas": list(ALPHAS)},
         "per_series": res, "summary": summary, "verdicts": verd},
        ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nraw results: {OUT}\ntime: {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
