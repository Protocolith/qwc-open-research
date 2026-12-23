#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H9: data quality, an application that follows from what was PROVEN, not from hope.

Earlier checks gave two firm facts about the detector:
    H1       it FINDS large, clean changes of shape (AUC 0.74 on non-financial data);
    H1-real  it does NOT find subtle real changes of market regime.

Instrument faults and corrupted data are a field where changes are LARGE AND CLEAN: a stuck sensor, a change of
units, a coarser grid, gaps filled by interpolation.

The honest competitor here is not EWMA or a volatility model but what is really used to control data quality: a
range check, a variance check and a repeated-value check. Some faults are missed by these BY CONSTRUCTION,
because neither range nor variance changes.

Faults (realistic, from telemetry practice):
    stuck        the sensor sticks at its last value
    rescale      the units change (x10)
    quantize     a coarser grid (rounding to a large step)
    interpolate  gaps are filled by linear interpolation
    spikes       rare single outliers
    smooth       somebody switched on a smoothing filter

rescale and spikes are visible to the range check, stuck to the variance check; quantize, interpolate and smooth
CHANGE ONLY THE SHAPE, with almost the same range and variance.

Run: python scripts/research/vol/h9_data_quality.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import pathlib
import time

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20260809)
BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_h9_data_quality.json"

WR, WB, WARM, SEG, NSER = 60, 180, 180, 120, 1800
TRIALS = 8


def closes(path):
    rows = list(csv.reader(open(path)))
    hdr = [c.lower() for c in rows[0]]
    if "close" not in hdr:
        return None
    ci = hdr.index("close")
    out = []
    for r in rows[1:]:
        try:
            out.append(float(r[ci]))
        except (ValueError, IndexError):
            pass
    a = np.array(out, float)
    return a[np.isfinite(a)]


def load_panel():
    B = {}
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv"))):
        c = closes(f)
        if c is None or len(c) < 900:
            continue
        B["non_" + os.path.basename(f)[:-4]] = c[-NSER:]
    for n in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d", "DAX_1d"]:
        c = closes(BASE / "data" / "research" / f"{n}.csv")
        if c is not None and len(c) >= 900:
            B["fin_" + n] = c[-NSER:]
    return B


# --------------------------- faults ---------------------------
def inject(x, kind, loc):
    """Corrupt a segment of the series as it happens in real telemetry."""
    y = x.copy().astype(float)
    lab = np.zeros(len(y))
    j0, j1 = loc, min(loc + SEG, len(y))
    seg = y[j0:j1]
    if kind == "stuck":                       # stuck sensor
        y[j0:j1] = y[j0 - 1]
    elif kind == "rescale":                   # units changed
        y[j0:j1] = seg * 10.0
    elif kind == "quantize":                  # coarser grid
        step = (np.percentile(x, 90) - np.percentile(x, 10)) / 8.0
        if step <= 0:
            return None, None
        y[j0:j1] = np.round(seg / step) * step
    elif kind == "interpolate":               # gaps filled linearly
        k = 6
        idx = np.arange(j0, j1)
        keep = idx[::k]
        y[j0:j1] = np.interp(idx, keep, y[keep])
    elif kind == "spikes":                    # rare single outliers
        m = max(3, (j1 - j0) // 20)
        pos = RNG.choice(np.arange(j0, j1), m, replace=False)
        amp = 6.0 * np.std(np.diff(x))
        y[pos] = y[pos] + amp * RNG.choice([-1.0, 1.0], m)
    elif kind == "smooth":                    # smoothing switched on
        w = 9
        pad = np.r_[seg[:w], seg, seg[-w:]]
        sm = np.convolve(pad, np.ones(w) / w, mode="same")[w:-w]
        y[j0:j1] = sm
    else:
        raise ValueError(kind)
    lab[j0:j1] = 1.0
    return y, lab


KINDS = ["stuck", "rescale", "quantize", "interpolate", "spikes", "smooth"]
SHAPE_ONLY = {"quantize", "interpolate", "smooth"}     # range and variance almost unchanged


# --------------------------- detectors ---------------------------
def norm_unit(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def d_qwc(x):
    """Our detector: distance between scaled windows of increments."""
    r = np.diff(x, prepend=x[0])
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        a, b = r[i - WR:i], r[i - WB:i - WR]
        if a.std() < 1e-12 or b.std() < 1e-12:
            s[i] = 1e3 if a.std() < 1e-12 else 0.0     # stuck -> maximum
            continue
        s[i] = stats.wasserstein_distance(norm_unit(a), norm_unit(b))
    return s


def d_range(x):
    """Range check, the most common control of data quality."""
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        base = x[i - WB:i - WR]
        lo, hi = base.min(), base.max()
        cur = x[i - WR:i]
        s[i] = float(np.mean((cur < lo) | (cur > hi)))
    return s


def d_var(x):
    """Variance check, the second most common control."""
    r = np.diff(x, prepend=x[0])
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        vr, vb = np.var(r[i - WR:i]), np.var(r[i - WB:i - WR])
        s[i] = abs(np.log((vr + 1e-12) / (vb + 1e-12)))
    return s


def d_repeat(x):
    """Repeated-value check: catches a stuck sensor, standard practice."""
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        cur = x[i - WR:i]
        s[i] = float(np.mean(np.diff(cur) == 0.0))
    return s


DET = {"QWC (shape)": d_qwc, "range check": d_range,
       "variance check": d_var, "repeated-value check": d_repeat}
STD = ["range check", "variance check", "repeated-value check"]


def auc(score, label):
    m = np.zeros(len(score), bool); m[WARM:] = True
    s, y = score[m], label[m].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    panel = load_panel()
    print("=== H9: DETECTION OF CORRUPTED DATA ===")
    print(f"series: {len(panel)}  |  fault types: {len(KINDS)}")
    print("honest competitors: the checks really used to control data quality\n")

    per = {k: {d: [] for d in DET} for k in KINDS}
    gaps = {k: [] for k in KINDS}
    t0 = time.time()
    for tr in range(TRIALS):
        for name, base in panel.items():
            loc = int(RNG.integers(300, len(base) - SEG - 20))
            for kind in KINDS:
                y, lab = inject(base, kind, loc)
                if y is None:
                    continue
                a = {d: auc(fn(y), lab) for d, fn in DET.items()}
                if not all(np.isfinite(v) for v in a.values()):
                    continue
                for d, v in a.items():
                    per[kind][d].append(v)
                gaps[kind].append(a["QWC (shape)"] - max(a[s] for s in STD))
        print(f"  run {tr+1}/{TRIALS} ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 60, end="\r")

    out, wins = {}, []
    hdr = f"{'fault':<14}" + "".join(f"{d:>21}" for d in DET) + f"{'gap':>10}{'p':>10}"
    print(hdr)
    for kind in KINDS:
        m = {d: float(np.mean(v)) for d, v in per[kind].items() if v}
        if not m:
            continue
        g = np.array(gaps[kind])
        p = float(stats.wilcoxon(g).pvalue) if len(g) > 8 and np.any(g != 0) else float("nan")
        bs = np.array([np.mean(RNG.choice(g, len(g), replace=True)) for _ in range(3000)])
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        mark = " ★" if (p == p and p < 0.05 and g.mean() > 0) else ""
        print(f"{kind:<14}" + "".join(f"{m[d]:>21.3f}" for d in DET) +
              f"{g.mean():>+10.3f}{p:>10.2g}{mark}")
        out[kind] = {"means": {d: round(v, 4) for d, v in m.items()},
                     "gap_mean": round(float(g.mean()), 4),
                     "gap_ci95": [round(c, 4) for c in ci],
                     "wilcoxon_p": p, "win_rate": round(float(np.mean(g > 0)), 3),
                     "runs": len(g), "shape_only": kind in SHAPE_ONLY}
        if p == p and p < 0.05 and g.mean() > 0 and ci[0] > 0:
            wins.append(kind)

    print("\n* QWC significantly better than the best standard check")
    shape_wins = [k for k in wins if k in SHAPE_ONLY]
    print(f"\ntypes won: {len(wins)} of {len(out)}  ({', '.join(wins) if wins else '—'})")
    print(f"of them 'shape only' (range and variance are blind): {len(shape_wins)} of {len(SHAPE_ONLY)}"
          f"  ({', '.join(shape_wins) if shape_wins else '—'})")

    if len(shape_wins) >= 2:
        verdict = "SUPPORTED"
        note = (f"A practical application was found that follows FROM WHAT WAS PROVEN: detection of data "
                f"corruption that changes only the shape. QWC is significantly better than standard checks on "
                f"{len(shape_wins)} of {len(SHAPE_ONLY)} such faults "
                f"({', '.join(shape_wins)}), where range and variance checks are blind "
                f"by construction.")
    elif len(wins) >= 2:
        verdict = "PARTIAL"
        note = (f"QWC is significantly better on {len(wins)} types ({', '.join(wins)}), but only on "
                f"{len(shape_wins)} of {len(SHAPE_ONLY)} 'shape only' ones. There is a niche, but narrower "
                f"than expected.")
    else:
        verdict = "REFUTED"
        note = ("Standard data-quality checks are not inferior. There is no practical "
                "application here either.")
    print(f"\nVERDICT H9: {verdict}\n  {note}")

    json.dump({"law": "H9-data-quality", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "n_series": len(panel), "faults": out,
               "wins": wins, "shape_only_wins": shape_wins, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
