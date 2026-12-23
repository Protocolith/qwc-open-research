#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H5: PILLAR C AGAINST HONEST BASELINES.

All 11 records of pillar C compare a measurement with a GAUSSIAN COPULA, independence or a Brownian control. These are
straw men: a practising risk manager knows that a Gaussian copula misses the joint tail and does NOT use it for tail
risk. Here the competitors are what is really used for portfolio tail risk:

  hist    historical simulation: empirical quantile of past portfolio returns. The industry standard. Joint crashes are
          included FOR FREE, because they are already in the portfolio history. A very strong baseline.
  tcop    t-copula with estimated degrees of freedom (standard since the 2000s, has tail dependence).
  gauss   Gaussian copula; a straw man, kept only for comparison with earlier statements.
  caware  the approach of pillar C: empirical marginals + measured tail dependence, simulated jointly.

Task: out-of-sample VaR and ES of a portfolio. Measure: does the breach rate match the nominal level (Kupiec test), and
how accurate is ES. Separately at 95% and 99%, because at 99% historical simulation has almost no observations, and
there a joint model could win on merit.

IMPORTANT (reproducibility): the original pillar C scripts read a panel from the temporary folder of a past session that
no longer exists, so the earlier C results are NOT REPRODUCIBLE. Here the panel is built from data/research.

Run: python scripts/research/vol/c_pillar_vs_honest_baselines.py
"""
from __future__ import annotations

import csv
import json
import pathlib

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20260809)
BASE = pathlib.Path(__file__).resolve().parents[3]
DDIR = BASE / "data" / "research"
OUT = BASE / "docs" / "proofs_c_pillar_baselines.json"

ASSETS = ["SPX_1d", "NIKKEI_1d", "FTSE_1d", "DAX_1d", "WTI_1d", "GOLD_1d"]
WIN = 750           # estimation window (about 3 years of daily data)
LEVELS = [0.95, 0.99]
NSIM = 20000


def load_series(name):
    p = DDIR / f"{name}.csv"
    rows = list(csv.reader(open(p)))
    hdr = [c.lower() for c in rows[0]]
    ti = hdr.index("time") if "time" in hdr else (hdr.index("date") if "date" in hdr else 0)
    ci = hdr.index("close")
    out = {}
    for r in rows[1:]:
        try:
            v = float(r[ci])
        except (ValueError, IndexError):
            continue
        if np.isfinite(v) and v > 0:
            out[r[ti]] = v
    return out


def build_panel():
    data = {a: load_series(a) for a in ASSETS}
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    R = np.column_stack([np.diff(np.log([data[a][t] for t in common])) for a in ASSETS])
    return R, common


# ------------------------- joint distribution models -------------------------
def sim_gauss(win, n):
    """Gaussian copula: normal marginals + correlation. A straw man."""
    mu, sd = win.mean(0), win.std(0) + 1e-12
    C = np.corrcoef(((win - mu) / sd).T)
    L = np.linalg.cholesky(C + np.eye(len(C)) * 1e-8)
    z = RNG.standard_normal((n, win.shape[1])) @ L.T
    return z * sd + mu


def _emp_quantile_transform(win, u):
    """Empirical marginals: turn uniforms into real returns."""
    out = np.empty_like(u)
    for j in range(win.shape[1]):
        out[:, j] = np.quantile(win[:, j], np.clip(u[:, j], 1e-4, 1 - 1e-4))
    return out


def sim_tcop(win, n, nu=None):
    """t-copula + EMPIRICAL marginals. Standard of advanced practice."""
    mu, sd = win.mean(0), win.std(0) + 1e-12
    Z = (win - mu) / sd
    C = np.corrcoef(Z.T)
    if nu is None:                       # nu is estimated from the marginals, not fitted to the answer
        dfs = [max(2.5, min(30, stats.t.fit(Z[:, j], floc=0, fscale=1)[0]))
               for j in range(Z.shape[1])]
        nu = float(np.median(dfs))
    L = np.linalg.cholesky(C + np.eye(len(C)) * 1e-8)
    g = RNG.standard_normal((n, win.shape[1])) @ L.T
    w = RNG.chisquare(nu, n) / nu
    t = g / np.sqrt(w)[:, None]
    u = stats.t.cdf(t, df=nu)
    return _emp_quantile_transform(win, u)


def sim_caware(win, n):
    """Approach of pillar C: empirical marginals + MEASURED lower tail
    dependence. The copula nu is chosen to reproduce the measured lambda and is
    not fitted to the final answer.
    """
    mu, sd = win.mean(0), win.std(0) + 1e-12
    Z = (win - mu) / sd
    C = np.corrcoef(Z.T)
    # measured lower tail dependence: share of joint hits in the worst 5%
    q = 0.05
    thr = np.quantile(Z, q, axis=0)
    below = Z < thr
    pairs, lam = 0, 0.0
    for i in range(Z.shape[1]):
        for j in range(i + 1, Z.shape[1]):
            both = np.mean(below[:, i] & below[:, j])
            lam += both / q
            pairs += 1
    lam = lam / max(1, pairs)      # this is lambda: P(both in the worst q) / q
    # Invert the EXACT tail-dependence formula of the t-copula instead of guessing,
    #   lambda(nu, rho) = 2 * T_{nu+1}( -sqrt((nu+1)(1-rho)/(1+rho)) )
    # and find the nu for which the formula gives the MEASURED lambda. Nothing is fitted to the
    # final answer: the only inputs are the measured dependence and the correlation.
    iu = np.triu_indices(C.shape[0], 1)
    rho = float(np.clip(np.mean(C[iu]), -0.95, 0.95))

    def lam_of(nu):
        arg = -np.sqrt((nu + 1.0) * (1.0 - rho) / (1.0 + rho))
        return 2.0 * stats.t.cdf(arg, df=nu + 1.0)

    lo, hi = 2.05, 60.0
    if lam >= lam_of(lo):
        nu = lo                                     # dependence stronger than a t-copula can give
    elif lam <= lam_of(hi):
        nu = hi                                     # almost no dependence -> nearly Gaussian
    else:
        for _ in range(50):                         # lam_of decreases in nu
            mid = (lo + hi) / 2
            if lam_of(mid) > lam:
                lo = mid
            else:
                hi = mid
        nu = (lo + hi) / 2
    return sim_tcop(win, n, nu=float(nu)), lam, float(nu)


def main():
    R, dates = build_panel()
    n, k = R.shape
    w = np.ones(k) / k                               # equally weighted portfolio
    port = R @ w
    print("=== H5: PILLAR C AGAINST HONEST BASELINES ===")
    print(f"assets: {ASSETS}")
    print(f"common dates: {len(dates)}, portfolio observations: {len(port)}, window {WIN}\n")
    print("question: does the approach of pillar C beat HISTORICAL SIMULATION, which is what people use?\n")

    res = {str(l): {m: {"breaches": 0, "total": 0, "es_err": []}
                    for m in ("hist", "gauss", "tcop", "caware")} for l in LEVELS}
    for l in LEVELS:
        res[str(l)]["_pairs"] = {"caware_only": 0, "hist_only": 0}
    lam_seen, nu_seen = [], []

    step = 5
    for i in range(WIN, n - 1, step):
        win = R[i - WIN:i]
        y = port[i]                                   # outcome of the NEXT day
        sims = {"gauss": sim_gauss(win, NSIM), "tcop": sim_tcop(win, NSIM)}
        ca, lam, nu = sim_caware(win, NSIM)
        sims["caware"] = ca
        lam_seen.append(lam); nu_seen.append(nu)
        pw = {m: s @ w for m, s in sims.items()}
        pw["hist"] = win @ w                          # historical simulation

        for lev in LEVELS:
            a = 1 - lev
            br = {}
            for m, p in pw.items():
                var = float(np.quantile(p, a))
                tail = p[p <= var]
                es = float(tail.mean()) if len(tail) else var
                d = res[str(lev)][m]
                d["total"] += 1
                br[m] = y < var
                if y < var:
                    d["breaches"] += 1
                    d["es_err"].append(abs(y - es))
            if br.get("caware") and not br.get("hist"):
                res[str(lev)]["_pairs"]["caware_only"] += 1
            elif br.get("hist") and not br.get("caware"):
                res[str(lev)]["_pairs"]["hist_only"] += 1

    print(f"measured lower tail dependence: "
          f"median lambda {np.median(lam_seen):.3f} (a Gaussian copula gives 0), "
          f"implied copula nu {np.median(nu_seen):.1f}\n")

    out = {}
    for lev in LEVELS:
        a = 1 - lev
        print(f"-- level {lev:.0%} (expected breach rate {a:.1%})")
        print(f"   {'method':<9}{'breaches':>9}{'expected':>11}{'dev., pp':>13}{'mean |ES error|':>17}")
        lev_out = {}
        for m in ("hist", "gauss", "tcop", "caware"):
            d = res[str(lev)][m]
            rate = d["breaches"] / d["total"]
            dev = (rate - a) * 100
            ese = float(np.mean(d["es_err"])) * 100 if d["es_err"] else float("nan")
            lev_out[m] = {"breach_rate": round(rate, 4), "expected": a,
                          "dev_pp": round(dev, 2), "es_abs_err_pct": round(ese, 4),
                          "n": d["total"]}
            print(f"   {m:<9}{rate:>9.3%}{a:>11.1%}{dev:>13.2f}{ese:>17.3f}")
        # whose breach rate is closer to nominal
        best = min(lev_out, key=lambda m: abs(lev_out[m]["dev_pp"]))
        print(f"   closest to nominal: {best}")
        d_hs = abs(lev_out["caware"]["dev_pp"]) - abs(lev_out["hist"]["dev_pp"])
        print(f"   C approach against historical simulation: {d_hs:+.2f} pp "
              f"({'better' if d_hs < 0 else 'worse'})\n")
        lev_out["_best"] = best
        lev_out["_caware_minus_hist_pp"] = round(d_hs, 3)
        out[str(lev)] = lev_out

    # -- STATISTICAL SIGNIFICANCE (otherwise noise would be declared a success) --
    # A difference of a fraction of a percent at ~1000 observations is a few breaches. Before
    # claiming anything we check: (1) the Kupiec test against nominal, (2) the exact
    # McNemar test for the PAIRED comparison with historical simulation.
    def kupiec_p(x, n, p0):
        if n == 0:
            return float("nan")
        ph = x / n
        if ph in (0.0, 1.0):
            return float("nan")
        ll0 = x * np.log(p0) + (n - x) * np.log(1 - p0)
        ll1 = x * np.log(ph) + (n - x) * np.log(1 - ph)
        return float(stats.chi2.sf(-2 * (ll0 - ll1), df=1))

    print("=" * 68)
    print("SIGNIFICANCE: without it any difference of a fraction of a percent is noise\n")
    sig = {}
    for lev in LEVELS:
        a = 1 - lev
        d = res[str(lev)]
        n_obs = d["hist"]["total"]
        print(f"-- level {lev:.0%}  (observations {n_obs}, expected breaches {a*n_obs:.1f})")
        row = {}
        for m in ("hist", "gauss", "tcop", "caware"):
            x = d[m]["breaches"]
            pk = kupiec_p(x, n_obs, a)
            lo_ci, hi_ci = stats.binom.interval(0.95, n_obs, x / n_obs)
            row[m] = {"breaches": x, "kupiec_p": round(pk, 4) if pk == pk else None,
                      "ci95_breaches": [int(lo_ci), int(hi_ci)]}
            verdict_k = "nominal NOT rejected" if (pk != pk or pk > 0.05) else "REJECTED"
            print(f"   {m:<8} breaches {x:>4}  CI95 [{int(lo_ci)}, {int(hi_ci)}]  "
                  f"Kupiec p={pk:.3f}  -> {verdict_k}")
        # paired comparison of caware and hist: McNemar on discordant outcomes
        b = res[str(lev)]["_pairs"]["caware_only"]
        c = res[str(lev)]["_pairs"]["hist_only"]
        pm = float(stats.binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else float("nan")
        row["_mcnemar"] = {"caware_only_breaches": b, "hist_only_breaches": c,
                           "p": round(pm, 4) if pm == pm else None}
        print(f"   paired caware against hist: they differ on {b + c} days "
              f"({b} only caware / {c} only hist), McNemar p={pm:.3f}")
        print(f"   -> the difference is {'SIGNIFICANT' if (pm == pm and pm < 0.05) else 'NOT significant'}\n")
        sig[str(lev)] = row
        out[str(lev)]["_significance"] = row

    # -- verdict: only with statistical significance --------------------------
    deep = out["0.99"]
    d99 = deep["_caware_minus_hist_pp"]
    pm99 = sig["0.99"]["_mcnemar"]["p"]
    signif = pm99 is not None and pm99 < 0.05
    if d99 < 0 and signif:
        verdict = "SUPPORTED"
        note = (f"At 99% the approach of pillar C is better calibrated than historical simulation "
                f"({d99:+.2f} pp), and the difference is STATISTICALLY SIGNIFICANT (McNemar p={pm99:.3f}).")
    elif d99 < 0:
        verdict = "NOT-SIGNIFICANT"
        note = (f"The direction is in our favour ({d99:+.2f} pp at 99%), but the difference is NOT significant "
                f"(McNemar p={pm99}). With this amount of data it is a few breaches, so "
                f"no advantage can be claimed. This needs more data, or "
                f"higher-frequency data, or withdrawal of the claim.")
    else:
        verdict = "REFUTED"
        note = (f"Historical simulation is no worse at 99% ({d99:+.2f} pp, not in our favour).")

    print("=" * 68)
    print(f"VERDICT H5: {verdict}\n  {note}")
    print("\n  Separately: the Gaussian copula does fail, but practitioners already know")
    print("  this and do not use it for tail risk. Beating it")
    print("  is not a competitive advantage.")

    json.dump({"law": "C-vs-baselines", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "assets": ASSETS, "window": WIN,
               "n_dates": len(dates), "levels": out, "significance": sig,
               "measured_tail_dependence_median": round(float(np.median(lam_seen)), 3),
               "notes": note,
               "reproducibility_note": ("Prior C-pillar scripts read their panel from a "
                                        "session scratchpad that no longer exists; those 11 "
                                        "records are currently NOT reproducible. This panel is "
                                        "rebuilt from data/research inside the repository."),
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
