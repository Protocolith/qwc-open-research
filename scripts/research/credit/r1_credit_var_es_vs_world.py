#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""R1: CREDIT RISK, our distribution laws against best practice.

WHAT IS CHECKED AND WHAT IS NOT
  (1) DEFAULT RISK OF A BORROWER (PD/LGD/EAD, IFRS 9, Basel IRB, Merton/KMV, CreditMetrics) needs data on defaults, which we do
      not have. Our laws say NOTHING about it.
  (2) CREDIT SPREAD RISK (distribution of changes in the value of credit, credit VaR, CVA, the CSR class of FRTB) is a PROBLEM
      ABOUT A DISTRIBUTION. This is what is checked.

DESIGN: surgical, not 'our black box against theirs'.
We take BEST PRACTICE, filtered historical simulation (FHS, Barone-Adesi) and conditional EVT (McNeil-Frey), and change EXACTLY ONE
DETAIL: where the SHAPE of the scaled residuals comes from.

    standard:  shape from a FIXED window (250 or 750 days);
    our law:   shape only from the last segment IN WHICH THE SHAPE DID NOT CHANGE; the boundary comes from our shape-change
               detector, the one that beat BOCPD and CUSUM on tail changes in W1.3.

The conditional scale (GARCH) is THE SAME in all arms, so any difference is the contribution of our law. The detector works on
residuals AFTER GARCH and cannot mistake a volatility burst for a change of shape.

Mandatory controls:
  - fhs-250: a fixed SHORT window. If the whole gain is 'a short window is better', this arm will show it.
  - fhs-750, evt-750: best practice on a long window.
  - normal / hs / ewma / garch-t / cornish-fisher: what banks run.

MEASURES are supervisory, not convenient for us:
  - Kupiec POF: unconditional coverage;
  - Christoffersen: independence of breaches;
  - Basel traffic light: share of 250-day windows in the green/yellow/red zone;
  - Acerbi-Szekely Z2: backtest of expected shortfall (FRTB);
  - pinball loss: a proper loss + Diebold-Mariano;
  - MEAN ES: the COST OF CAPITAL. A model easily passes coverage if it exaggerates, so safety is compared AT EQUAL COST.

Run: python scripts/research/credit/r1_credit_var_es_vs_world.py
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import time

import numpy as np
from scipy import optimize, stats

BASE = pathlib.Path(__file__).resolve().parents[3]
DATA = BASE / "data" / "research" / "credit"
OUT = BASE / "docs" / "proofs_r1_credit.json"

WARM = 750          # warm-up of 3 years, as in banking practice
REFIT = 50          # GARCH is re-estimated every 50 days (banks: once a month)
POOL_MAX = 750
POOL_MIN = 250      # with fewer the 99% quantile is unreliable
WR, WB = 60, 180    # windows of our detector (the same as in W1.3/W2.1/W2.2)
THR_WIN = 750       # window of the rolling detector threshold
BREAK_RATE = 1 / 250  # target: about one regime change per year
RNG = np.random.default_rng(20260815)
ALPHAS = (0.99, 0.975)


# ======================== data ========================
def _col(path, name):
    rows = list(csv.reader(open(path)))
    hdr = [c.strip().lower() for c in rows[0]]
    i = hdr.index(name)
    return np.array([float(r[i]) for r in rows[1:] if len(r) > i and r[i]], float)


def load_panel() -> dict[str, np.ndarray]:
    """Loss for each series. Every panel has its own sign convention."""
    panel = {}
    for f in sorted((DATA / "etf").glob("*.csv")):
        c = _col(f, "close")
        panel["ETF:" + f.stem] = -np.diff(np.log(c))        # falling price = loss
    for f in sorted((DATA / "excess").glob("*.csv")):
        cr, ts = _col(f, "credit_close"), _col(f, "treasury_close")
        panel["CSR:" + f.stem] = -(np.diff(np.log(cr)) - np.diff(np.log(ts)))
    for f in sorted((DATA / "oas").glob("*.csv")):
        c = _col(f, "close")
        panel["OAS:" + f.stem] = np.diff(np.log(c))         # widening = loss
    out = {}
    for k, v in panel.items():
        v = v[np.isfinite(v)]
        if len(v) >= WARM + 400 and v.std() > 0:
            out[k] = v
    return out


# ======================== GARCH(1,1)-t: common conditional scale ========================
def _nll(p, xs, x2s, v0):
    """Negative log-likelihood. Python lists instead of numpy: three times faster for
    a recursion of 750 steps, which cannot be vectorised.
    """
    al, be, nu = p
    if al < 0 or be < 0 or al + be >= 0.999 or nu <= 2.1 or nu > 60:
        return 1e10
    om = v0 * (1.0 - al - be)                    # variance targeting
    if om <= 0:
        return 1e10
    c = (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)
         - 0.5 * math.log(math.pi * (nu - 2)))
    s2 = v0
    ll = 0.0
    for i in range(len(xs)):
        if s2 <= 1e-18:
            return 1e10
        ll += c - 0.5 * math.log(s2) - (nu + 1) / 2 * math.log1p(x2s[i] / s2 / (nu - 2))
        s2 = om + al * x2s[i] + be * s2
    return -ll


def fit_garch(x):
    v0 = max(float(x.var()), 1e-14)
    xs, x2s = x.tolist(), (x * x).tolist()
    best, bp = 1e11, (0.08, 0.90, 6.0)
    for st in ((0.08, 0.90, 6.0), (0.15, 0.80, 4.0)):
        try:
            r = optimize.minimize(_nll, st, args=(xs, x2s, v0), method="Nelder-Mead",
                                  options={"maxiter": 200, "xatol": 1e-6, "fatol": 1e-5})
            if r.fun < best:
                best, bp = float(r.fun), tuple(float(q) for q in r.x)
        except Exception:                                       # noqa: BLE001
            pass
    al, be, nu = bp
    return v0 * (1 - al - be), al, be, nu


def garch_path(x):
    """Conditional sigma for each day + scaled residuals.
    Parameters are re-estimated every REFIT days ONLY from the past.
    """
    n = len(x)
    sig = np.zeros(n)
    prm = fit_garch(x[:WARM])
    s2 = float(x[:WARM].var())
    for t in range(n):
        if t > WARM and (t - WARM) % REFIT == 0:
            prm = fit_garch(x[max(0, t - POOL_MAX):t])
        om, al, be, _ = prm
        sig[t] = math.sqrt(max(s2, 1e-18))
        s2 = om + al * x[t] * x[t] + be * s2
        if not np.isfinite(s2) or s2 <= 0:
            s2 = float(x[:t + 1].var()) if t > 10 else 1e-8
    return sig, x / np.maximum(sig, 1e-16)


# ======================== OUR shape-change detector ========================
def shape_breaks(z):
    """For each t, the index of the LAST change of shape before t.

    Detector of W1.3: Wasserstein distance between SCALED windows. It works on residuals
    AFTER GARCH, so a volatility burst cannot be taken for a change of shape.

    THE THRESHOLD IS ROLLING, from past values of the score itself. A fixed threshold from the
    warm-up was rejected in a trial run: for series whose warm-up fell into the 2008 crisis it
    was unreachable and the detector stayed silent for 4000 days. The rolling threshold is set
    to the target rate BREAK_RATE (about one change per year). Only past data are used.
    """
    n = len(z)
    score = np.zeros(n)
    for i in range(WB, n):
        a, b = z[i - WR:i], z[i - WB:i - WR]
        sa, sb = a.std(), b.std()
        if sa < 1e-14 or sb < 1e-14:
            continue
        score[i] = stats.wasserstein_distance((a - a.mean()) / sa, (b - b.mean()) / sb)

    q = 1.0 - BREAK_RATE
    last = np.zeros(n, int)
    cur = 0
    fired = []
    for i in range(n):
        lo = max(WB, i - THR_WIN)
        if i > WB + 100:
            past = score[lo:i]
            past = past[past > 0]
            if len(past) > 50 and score[i] > np.quantile(past, q):
                cur = i
                fired.append(i)
        last[i] = cur
    return last, fired


def placebo_breaks(n, fired):
    """PLACEBO, the decisive control.

    The same NUMBER of changes and the same shortening of the pool, but the moments are chosen
    AT RANDOM. If the gain also appears with the placebo, it comes from the variable window
    length and not from the detector.
    """
    last = np.zeros(n, int)
    if fired:
        pos = np.sort(RNG.choice(np.arange(WB + 100, n), size=len(fired),
                                 replace=False))
        cur, j = 0, 0
        for i in range(n):
            while j < len(pos) and pos[j] <= i:
                cur = int(pos[j]); j += 1
            last[i] = cur
    return last


# ======================== tail estimates ========================
def gpd_mom(y):
    """GPD by the method of moments: more stable than ML with 30-50 exceedances."""
    m, v = float(y.mean()), float(y.var())
    if v <= 1e-18 or m <= 0:
        return 0.0, max(m, 1e-9)
    xi = float(np.clip(0.5 * (1 - m * m / v), -0.4, 0.45))
    return xi, max(m * (1 - xi), 1e-12)


def evt_qe(z, alpha, q0=0.95):
    """Conditional EVT after McNeil-Frey: the tail above the threshold is GPD."""
    u = float(np.quantile(z, q0))
    exc = z[z > u] - u
    if len(exc) < 20:
        return emp_qe(z, alpha)
    xi, be = gpd_mom(exc)
    fr = len(exc) / len(z)
    if abs(xi) > 1e-6:
        var = u + be / xi * (((1 - alpha) / fr) ** (-xi) - 1)
    else:
        var = u + be * math.log(fr / (1 - alpha))
    es = var + (be + xi * (var - u)) / (1 - xi) if xi < 1 else var * 1.5
    return float(var), float(es)


def emp_qe(z, alpha):
    q = float(np.quantile(z, alpha))
    tail = z[z >= q]
    return q, (float(tail.mean()) if len(tail) else q)


# ======================== supervisory tests ========================
def kupiec(nb, n, al):
    p = 1 - al
    if nb == 0:
        lr = -2 * n * math.log(1 - p)
    else:
        ph = nb / n
        lr = -2 * ((n - nb) * math.log(1 - p) + nb * math.log(p)
                   - (n - nb) * math.log(1 - ph) - nb * math.log(ph))
    return float(1 - stats.chi2.cdf(max(lr, 0.0), 1))


def christoffersen(b):
    n00 = n01 = n10 = n11 = 0
    for i in range(1, len(b)):
        if b[i - 1] == 0 and b[i] == 0: n00 += 1
        elif b[i - 1] == 0 and b[i] == 1: n01 += 1
        elif b[i - 1] == 1 and b[i] == 0: n10 += 1
        else: n11 += 1
    d0, d1 = n00 + n01, n10 + n11
    if d0 == 0 or d1 == 0 or n01 + n11 == 0:
        return None
    p01, p11 = n01 / d0, n11 / d1
    p = (n01 + n11) / (d0 + d1)
    if p <= 0 or p >= 1 or p01 <= 0 or p11 <= 0 or p11 >= 1:
        return None
    lr = -2 * ((n00 + n10) * math.log(1 - p) + (n01 + n11) * math.log(p)
               - n00 * math.log(1 - p01) - n01 * math.log(p01)
               - n10 * math.log(1 - p11) - n11 * math.log(p11))
    return float(1 - stats.chi2.cdf(max(lr, 0.0), 1))


def basel_zones(b):
    """Basel traffic light: share of 250-day windows in each zone (99% level)."""
    if len(b) < 250:
        return {}
    w = np.convolve(b, np.ones(250, int), mode="valid")
    return {"green": float(np.mean(w <= 4)), "yellow": float(np.mean((w >= 5) & (w <= 9))),
            "red": float(np.mean(w >= 10))}


def acerbi_z2(loss, var, es, al):
    """Acerbi-Szekely Z2. About 0 under the null; NEGATIVE = ES too low (dangerous)."""
    m = loss > var
    if m.sum() == 0:
        return float("nan")
    return float(np.sum(loss[m] / es[m]) / (len(loss) * (1 - al)) - 1)


def pinball(loss, var, al):
    d = loss - var
    return float(np.mean(np.where(d >= 0, al * d, (al - 1) * d)))


def dm(l1, l2):
    """Diebold-Mariano with Newey-West correction (lag 5)."""
    d = np.asarray(l1) - np.asarray(l2)
    n = len(d)
    if n < 30 or d.std() == 0:
        return float("nan")
    s = float(np.var(d))
    for lag in range(1, 6):
        s += 2 * (1 - lag / 6) * float(np.cov(d[lag:], d[:-lag])[0, 1])
    if s <= 0:
        return float("nan")
    return float(d.mean() / math.sqrt(s / n))


# ======================== run of one series ========================
ARMS = ["normal", "hs-250", "hs-750", "ewma", "garch-t", "cornish-fisher",
        "fhs-250", "fhs-750", "evt-750", "shape-placebo",
        "qwc-shape", "qwc-shape-evt"]


def run_series(x):
    n = len(x)
    sig, z = garch_path(x)
    last, fired = shape_breaks(z)
    last_pl = placebo_breaks(n, fired)
    idx = np.arange(WARM, n - 1)

    ew = np.zeros(n)
    s2 = float(x[:WARM].var())
    for t in range(n):
        ew[t] = math.sqrt(max(s2, 1e-18))
        s2 = 0.94 * s2 + 0.06 * x[t] * x[t]

    V = {a: {al: np.zeros(len(idx)) for al in ALPHAS} for a in ARMS}
    E = {a: {al: np.zeros(len(idx)) for al in ALPHAS} for a in ARMS}
    pool = np.zeros(len(idx))
    pool_pl = np.zeros(len(idx))

    def pool_from(lastarr, t):
        s = max(int(lastarr[t]), t + 1 - POOL_MAX)
        if t + 1 - s < POOL_MIN:
            s = max(0, t + 1 - POOL_MIN)
        return s

    for k, t in enumerate(idx):
        sn = sig[t + 1]
        w750, w250 = x[max(0, t - 749):t + 1], x[max(0, t - 249):t + 1]
        z750, z250 = z[max(0, t - 749):t + 1], z[max(0, t - 249):t + 1]
        zq = z[pool_from(last, t):t + 1]
        zpl = z[pool_from(last_pl, t):t + 1]
        pool[k], pool_pl[k] = len(zq), len(zpl)

        mu, sd = float(w750.mean()), float(w750.std())
        sk, ku = float(stats.skew(z750)), float(stats.kurtosis(z750))
        for al in ALPHAS:
            zn = stats.norm.ppf(al)
            V["normal"][al][k] = mu + sd * zn
            E["normal"][al][k] = mu + sd * stats.norm.pdf(zn) / (1 - al)
            for nm, w in (("hs-250", w250), ("hs-750", w750)):
                V[nm][al][k], E[nm][al][k] = emp_qe(w, al)
            V["ewma"][al][k] = ew[t + 1] * zn
            E["ewma"][al][k] = ew[t + 1] * stats.norm.pdf(zn) / (1 - al)
            nu = 6.0
            tp = stats.t.ppf(al, nu)
            sc = math.sqrt((nu - 2) / nu)
            V["garch-t"][al][k] = sn * tp * sc
            E["garch-t"][al][k] = sn * sc * (stats.t.pdf(tp, nu) / (1 - al)
                                             * (nu + tp * tp) / (nu - 1))
            cf = (zn + (zn ** 2 - 1) * sk / 6 + (zn ** 3 - 3 * zn) * ku / 24
                  - (2 * zn ** 3 - 5 * zn) * sk ** 2 / 36)
            V["cornish-fisher"][al][k] = ew[t + 1] * cf
            E["cornish-fisher"][al][k] = ew[t + 1] * cf * 1.15
            for nm, zz in (("fhs-250", z250), ("fhs-750", z750)):
                q, e = emp_qe(zz, al)
                V[nm][al][k], E[nm][al][k] = sn * q, sn * e
            q, e = evt_qe(z750, al)
            V["evt-750"][al][k], E["evt-750"][al][k] = sn * q, sn * e
            q, e = emp_qe(zpl, al)                       # placebo
            V["shape-placebo"][al][k], E["shape-placebo"][al][k] = sn * q, sn * e
            # -- OURS: THE SAME scale, ONLY the source of the shape differs --
            q, e = emp_qe(zq, al)
            V["qwc-shape"][al][k], E["qwc-shape"][al][k] = sn * q, sn * e
            q, e = evt_qe(zq, al)
            V["qwc-shape-evt"][al][k], E["qwc-shape-evt"][al][k] = sn * q, sn * e

    real = x[idx + 1]
    out = {"n_test": int(len(idx)),
           "shape_breaks": int(np.sum(np.diff(last[WARM:]) > 0)),
           "median_pool": float(np.median(pool)),
           "short_pool_share": float(np.mean(pool < POOL_MAX)),
           "placebo_median_pool": float(np.median(pool_pl)), "arms": {}}
    losses = {}
    for a in ARMS:
        out["arms"][a] = {}
        for al in ALPHAS:
            v, e = V[a][al], E[a][al]
            ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
            vv, ee, rr = v[ok], e[ok], real[ok]
            b = (rr > vv).astype(int)
            d = {"breaches": int(b.sum()), "expected": round(len(b) * (1 - al), 1),
                 "kupiec_p": round(kupiec(int(b.sum()), len(b), al), 4),
                 "christoffersen_p": christoffersen(b),
                 "acerbi_z2": acerbi_z2(rr, vv, ee, al),
                 "pinball": pinball(rr, vv, al), "mean_es": float(np.mean(ee))}
            if al == 0.99:
                d["basel"] = basel_zones(b)
            out["arms"][a][str(al)] = d
            dd = rr - vv
            losses[(a, al)] = np.where(dd >= 0, al * dd, (al - 1) * dd)
    return out, losses


# ════════════════════════ main ════════════════════════
def main() -> None:
    panel = load_panel()
    print("=== R1: CREDIT SPREAD RISK AGAINST BEST PRACTICE ===")
    print(f"series: {len(panel)} |  warm-up {WARM} days  |  levels "
          f"{', '.join(f'{a:.1%}' for a in ALPHAS)}")
    print("the scale (GARCH) is THE SAME for all arms; only the source of the SHAPE differs")
    print("the detector works on residuals AFTER GARCH: a volatility burst")
    print("cannot be taken for a change of shape\n")

    res, LOSS = {}, {}
    t0 = time.time()
    for i, (nm, x) in enumerate(panel.items(), 1):
        r, ls = run_series(x)
        res[nm] = r
        LOSS[nm] = ls
        print(f"[{i:2d}/{len(panel)}] {nm:22s} n={r['n_test']:5d} "
              f"shape changes={r['shape_breaks']:3d} median pool={r['median_pool']:5.0f} "
              f"({time.time()-t0:.0f} s)")

    # -- summary --
    print("\n" + "═" * 104)
    print("SUMMARY OF THE PANEL (averaged over series)")
    print("═" * 104)
    summary = {}
    for al in ALPHAS:
        print(f"\n--- level {al:.1%} ───")
        print(f"{'method':<16}{'breach/exp':>15}{'Kupiec ok':>11}{'Christ ok':>11}"
              f"{'green':>10}{'Z2 (ES)':>10}{'pinball':>12}{'mean ES':>10}")
        rows = []
        for a in ARMS:
            g = lambda k: [res[s]["arms"][a][str(al)][k] for s in res]      # noqa: E731
            br, ex = np.mean(g("breaches")), np.mean(g("expected"))
            ku = np.mean([p > 0.05 for p in g("kupiec_p")])
            ch = np.mean([(p or 0) > 0.05 for p in g("christoffersen_p")])
            gr = (np.mean([res[s]["arms"][a][str(al)]["basel"].get("green", np.nan)
                           for s in res]) if al == 0.99 else float("nan"))
            z2, pb, me = np.nanmean(g("acerbi_z2")), np.mean(g("pinball")), np.mean(g("mean_es"))
            rows.append({"arm": a, "breaches": br, "expected": ex, "kupiec_ok": ku,
                         "christ_ok": ch, "basel_green": gr, "z2": z2,
                         "pinball": pb, "mean_es": me})
            print(f"{a:<16}{br:>8.1f}/{ex:<6.1f}{ku:>10.0%}{ch:>11.0%}"
                  f"{('—' if np.isnan(gr) else f'{gr:.0%}'):>10}{z2:>10.3f}"
                  f"{pb:>12.3e}{me:>10.5f}")
        summary[str(al)] = rows

    # -- decisive comparison --
    print("\n" + "═" * 104)
    print("DECISIVE COMPARISON: ours against the standard")
    print("Wilcoxon over series on pinball loss  |  DM = Diebold-Mariano on pooled losses")
    print("dES = how much more or less capital is needed (minus = ours is cheaper)")
    print("═" * 104)
    verd = {}
    for ours in ("qwc-shape", "qwc-shape-evt"):
        for al in ALPHAS:
            print(f"\n── {ours} @ {al:.1%} ──")
            for c in ("shape-placebo", "fhs-750", "fhs-250", "evt-750",
                      "hs-250", "garch-t", "ewma"):
                a1 = np.array([res[s]["arms"][ours][str(al)]["pinball"] for s in res])
                a2 = np.array([res[s]["arms"][c][str(al)]["pinball"] for s in res])
                won = int(np.sum(a1 < a2))
                try:
                    p = float(stats.wilcoxon(a1, a2).pvalue)
                except ValueError:
                    p = float("nan")
                rel = float(np.mean((a2 - a1) / a2))
                t_dm = dm(np.concatenate([LOSS[s][(ours, al)] for s in res]),
                          np.concatenate([LOSS[s][(c, al)] for s in res]))
                e1 = np.mean([res[s]["arms"][ours][str(al)]["mean_es"] for s in res])
                e2 = np.mean([res[s]["arms"][c][str(al)]["mean_es"] for s in res])
                k1 = np.mean([res[s]["arms"][ours][str(al)]["kupiec_p"] > 0.05 for s in res])
                k2 = np.mean([res[s]["arms"][c][str(al)]["kupiec_p"] > 0.05 for s in res])
                sig_ = (p == p and p < 0.05 and won > len(res) / 2)
                verd[f"{ours}|{c}|{al}"] = {
                    "series_won": won, "of": len(res), "wilcoxon_p": None if p != p else p,
                    "mean_rel_pinball_gain": rel, "dm_t": None if t_dm != t_dm else t_dm,
                    "kupiec_ok_ours": float(k1), "kupiec_ok_them": float(k2),
                    "es_ratio": float(e1 / e2), "significant": bool(sig_)}
                print(f"{'★' if sig_ else ' '} against {c:<15} series {won:2d}/{len(res)} · "
                      f"pinball {rel:+.2%} (p={p:.3g}, DM t={t_dm:+.2f}) · "
                      f"Kupiec ok {k1:.0%} against {k2:.0%} · ΔES {e1/e2-1:+.2%}")

    OUT.write_text(json.dumps(
        {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
         "scope": "credit SPREAD risk (FRTB CSR / credit VaR / CVA). "
                  "NOT obligor default risk (PD/LGD/EAD, IFRS9, Basel IRB).",
         "design": "surgical: identical GARCH scale for every arm; only the source "
                   "of the SHAPE pool differs. Detector runs on POST-GARCH residuals. "
                   "Controls fhs-250/fhs-750 separate 'short window' from 'shape-aware "
                   "window'. A PLACEBO arm with the same number of breaks placed at "
                   "RANDOM times is the decisive control: if the gain survives on the "
                   "placebo, it comes from variable window length, not from our law.",
         "config": {"warmup": WARM, "refit": REFIT, "pool_min": POOL_MIN,
                    "pool_max": POOL_MAX, "detector_windows": [WR, WB],
                    "alphas": list(ALPHAS)},
         "series": {k: int(len(v)) for k, v in panel.items()},
         "per_series": res, "summary": summary, "verdicts": verd},
        ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nraw results: {OUT}\ntime: {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
