# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Volume bars, QWC dv features, causal ZigZag episodes. Everything is causal by construction:
a quantity at bar k only reads bars <= k (verified by tests/test_causality.py).

Three feature functions are withheld; see studies/hazard/WITHHELD.md.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

J = 60            # horizon in volume bars
ATR_N = 14
RV_N = 20
WARM = 40         # first bar index where zigzag starts
BASE_EPS = 0.05
FRAC = 1.0 / 8.0  # volume-bar size as a fraction of the 30-day past median daily quote volume
MS_DAY = 86_400_000

# ------------------------------------------------------------------ raw data


def read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None)
    if not np.issubdtype(df.iloc[:, 0].dtype, np.number):
        df = df.iloc[1:].astype(float)
    t = df.iloc[:, 0].astype("int64").to_numpy()
    t = np.where(t > 10**14, t // 1000, t)  # microseconds (2025+) -> ms
    out = pd.DataFrame({"t": t, "o": df.iloc[:, 1].astype(float), "h": df.iloc[:, 2].astype(float),
                        "l": df.iloc[:, 3].astype(float), "c": df.iloc[:, 4].astype(float),
                        "qv": df.iloc[:, 7].astype(float), "tbq": df.iloc[:, 10].astype(float)})
    return out


def load_symbol(raw_dir: Path, sym: str) -> pd.DataFrame:
    parts = [read_zip(p) for p in sorted((raw_dir / sym).glob(f"{sym}-1h-*.zip"))]
    df = pd.concat(parts).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    return df

# ------------------------------------------------------------------ volume bars


@dataclass
class Bars:
    t_end: np.ndarray; o: np.ndarray; h: np.ndarray; l: np.ndarray; c: np.ndarray
    qv: np.ndarray; tbq: np.ndarray; n_src: np.ndarray; V: np.ndarray

    @property
    def n(self) -> int:
        return len(self.c)


def volume_bars(t, o, h, l, c, qv, tbq) -> Bars:
    """Fixed-fraction volume bars. Threshold for a bar uses only completed UTC days strictly
    before the day of the bar's first source bar."""
    t = np.asarray(t, dtype=np.int64)
    day = t // MS_DAY
    ud, inv = np.unique(day, return_inverse=True)
    dsum = np.bincount(inv, weights=qv)
    dmap = dict(zip(ud.tolist(), dsum.tolist()))
    # a day counts as completed only if it has 24 source bars
    cnt = dict(zip(ud.tolist(), np.bincount(inv).tolist()))
    thr_cache: dict[int, float] = {}

    def thr(d: int) -> float:
        if d not in thr_cache:
            vals = [dmap[x] for x in range(d - 30, d) if x in dmap and cnt[x] == 24]
            thr_cache[d] = FRAC * float(np.median(vals)) if len(vals) >= 25 else float("nan")
        return thr_cache[d]

    ro, rh, rl, rc, rq, rt, rn, rv, rtb = [], [], [], [], [], [], [], [], []
    acc = None
    n = len(t)
    for i in range(n):
        if acc is None:
            V = thr(int(day[i]))
            if V != V:
                continue
            acc = [o[i], h[i], l[i], c[i], qv[i], tbq[i], 1, V]
        else:
            acc[1] = max(acc[1], h[i]); acc[2] = min(acc[2], l[i]); acc[3] = c[i]
            acc[4] += qv[i]; acc[5] += tbq[i]; acc[6] += 1
        if acc[4] >= acc[7]:
            ro.append(acc[0]); rh.append(acc[1]); rl.append(acc[2]); rc.append(acc[3])
            rq.append(acc[4]); rtb.append(acc[5]); rn.append(acc[6]); rv.append(acc[7])
            rt.append(int(t[i]) + 3_600_000)
            acc = None
    a = np.asarray
    return Bars(a(rt, dtype=np.int64), a(ro), a(rh), a(rl), a(rc), a(rq), a(rtb), a(rn, dtype=float), a(rv))

# ------------------------------------------------------------------ withheld feature functions


def density_weight(*_args, **_kwargs):
    """Withheld: derives from third-party work. See studies/hazard/WITHHELD.md."""
    raise NotImplementedError("density_weight is withheld; see studies/hazard/WITHHELD.md")


def calculate_pom(*_args, **_kwargs):
    """Withheld: derives from third-party work. See studies/hazard/WITHHELD.md."""
    raise NotImplementedError("calculate_pom is withheld; see studies/hazard/WITHHELD.md")


def atr_series(h, l, c, n=ATR_N):
    tr = np.empty(len(c))
    tr[0] = h[0] - l[0]
    pc = c[:-1]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - pc), np.abs(l[1:] - pc)))
    cs = np.concatenate([[0.0], np.cumsum(tr)])
    out = np.full(len(c), np.nan)
    out[n:] = (cs[n + 1:] - cs[1:-n]) / n  # mean TR of bars k-n+1..k, k>=n
    return out


def alpha_series(atr, n=ATR_N):
    a = np.full(len(atr), np.nan)
    cur, past = atr[n:], atr[:-n]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(past > 0.0, cur / past, 1.0)
    a[n:] = np.clip(r, 0.05, 20.0)
    return a


def qwc_bar_features(*_args, **_kwargs):
    """Withheld: derives from third-party work. See studies/hazard/WITHHELD.md."""
    raise NotImplementedError("qwc_bar_features is withheld; see studies/hazard/WITHHELD.md")


# ------------------------------------------------------------------ causal ZigZag


def zigzag(h, l, c, atr, k_atr=2.0, start=WARM):
    """Return arrays (e, conf, typ): extreme bar, confirmation bar, +1 high pivot / -1 low pivot."""
    n = len(c)
    E, C, T = [], [], []
    state = 0  # 0 undecided, +1 tracking high (up-leg), -1 tracking low (down-leg)
    H = L = None; Hi = Li = -1
    k = start
    while k < n:
        thr = k_atr * atr[k]
        if state == 0:
            if H is None:
                H, Hi, L, Li = h[k], k, l[k], k
            else:
                if h[k] > H: H, Hi = h[k], k
                if l[k] < L: L, Li = l[k], k
            if c[k] - L >= thr:
                E.append(Li); C.append(k); T.append(-1); state = +1; H = None
            elif H - c[k] >= thr:
                E.append(Hi); C.append(k); T.append(+1); state = -1; L = None
        elif state == +1:  # tracking high after a low pivot
            if H is None or h[k] > H: H, Hi = h[k], k
            if H - c[k] >= thr:
                E.append(Hi); C.append(k); T.append(+1); state = -1; L = None
        else:
            if L is None or l[k] < L: L, Li = l[k], k
            if c[k] - L >= thr:
                E.append(Li); C.append(k); T.append(-1); state = +1; H = None
        k += 1
    return np.array(E, dtype=np.int64), np.array(C, dtype=np.int64), np.array(T, dtype=np.int64)

# ------------------------------------------------------------------ features per bar & episodes

BASE_NAMES = ["lag", "prevT", "amp", "logrv", "logatr", "lognsrc", "logrho", "hsin", "hcos", "dsin", "dcos"]
QWC_NAMES = ["dv", "w", "ratio", "dvx", "w5", "dvx5", "cumw", "cumdvx_al", "dv_al", "alpha"]


def bar_arrays(b: Bars) -> dict:
    atr = atr_series(b.h, b.l, b.c)
    alpha = alpha_series(atr)
    lr = np.concatenate([[np.nan], np.diff(np.log(b.c))])
    cs = np.concatenate([[0.0], np.nancumsum(lr)]); cs2 = np.concatenate([[0.0], np.nancumsum(lr ** 2)])
    n = b.n
    rv = np.full(n, np.nan)
    k = np.arange(RV_N, n)  # returns k-RV_N+1..k are all defined for k>=RV_N
    s1 = cs[k + 1] - cs[k - RV_N + 1]; s2 = cs2[k + 1] - cs2[k - RV_N + 1]
    rv[k] = np.sqrt(np.maximum(s2 / RV_N - (s1 / RV_N) ** 2, 0.0))
    dv_vol = np.where(b.qv > 0, (2 * b.tbq - b.qv) / b.qv, 0.0)
    pom = calculate_pom(b.o, b.h, b.l, b.c)
    dv_candle = np.where(pom != -1.0, 2.0 * pom - 1.0, 0.0)
    return {"atr": atr, "alpha": alpha, "rv": rv, "dv_vol": dv_vol, "dv_candle": dv_candle,
            "rho": b.qv / b.V, "nsrc": b.n_src}


def roll_mean(x, k, w=5):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    return (cs[k + 1] - cs[k + 1 - w]) / w


def build_episodes(b: Bars, arr: dict, dv: np.ndarray, sym_id: int) -> dict:
    """Episodes with features at origin c (bars <= c) and the target T (uses future by design)."""
    e, cf, typ = zigzag(b.h, b.l, b.c, arr["atr"])
    M = len(e)
    if M < 3:
        return {}
    w, ratio, dvx = (np.nan_to_num(x) for x in qwc_bar_features(dv, arr["alpha"]))  # bars k<14 are never used
    cw = np.concatenate([[0.0], np.cumsum(w)]); cd = np.concatenate([[0.0], np.cumsum(dvx)])
    m = np.arange(1, M - 1)  # origin pivot index; target = pivot m+1
    c = cf[m]; e1 = e[m]; tm = typ[m]
    price = np.where(typ == 1, b.h[e], b.l[e])
    T = e[m + 1] - c
    feats = {
        "lag": np.log1p(c - e1),
        "prevT": np.log1p(e1 - cf[m - 1]),
        "amp": np.abs(price[m] - price[m - 1]) / arr["atr"][c],
        "logrv": np.log(np.maximum(arr["rv"][c], 1e-9)),
        "logatr": np.log(arr["atr"][c] / b.c[c]),
        "lognsrc": np.log(roll_mean(arr["nsrc"], c)),
        "logrho": np.log(np.maximum(roll_mean(arr["rho"], c), 1e-9)),
    }
    hrs = (b.t_end[c] // 3_600_000) % 24
    dow = ((b.t_end[c] // MS_DAY) + 4) % 7
    feats["hsin"] = np.sin(2 * np.pi * hrs / 24); feats["hcos"] = np.cos(2 * np.pi * hrs / 24)
    feats["dsin"] = np.sin(2 * np.pi * dow / 7); feats["dcos"] = np.cos(2 * np.pi * dow / 7)
    s = -tm  # direction of the new leg
    feats.update({
        "dv": dv[c], "w": w[c], "ratio": ratio[c], "dvx": dvx[c],
        "w5": roll_mean(w, c), "dvx5": roll_mean(dvx, c),
        "cumw": cw[c + 1] - cw[e1], "cumdvx_al": s * (cd[c + 1] - cd[e1]),
        "dv_al": s * dv[c], "alpha": arr["alpha"][c],
    })
    X = np.column_stack([feats[k] for k in BASE_NAMES + QWC_NAMES])
    ok = np.isfinite(X).all(axis=1)
    return {"X": X[ok], "T": T[ok], "t_origin": b.t_end[c][ok], "t_res": b.t_end[cf[m + 1]][ok],
            "sym": np.full(int(ok.sum()), sym_id), "origin_bar": c[ok]}


def block_permute(dv: np.ndarray, t_end: np.ndarray, rng: np.random.Generator, block: int = 20) -> np.ndarray:
    """Permute blocks of `block` consecutive dv values within each calendar year."""
    years = pd.to_datetime(t_end, unit="ms").year.to_numpy()
    out = dv.copy()
    for y in np.unique(years):
        idx = np.where(years == y)[0]
        nb = int(np.ceil(len(idx) / block))
        order = rng.permutation(nb)
        pieces = [idx[i * block:(i + 1) * block] for i in range(nb)]
        src = np.concatenate([pieces[i] for i in order])
        out[idx] = dv[src]
    return out
