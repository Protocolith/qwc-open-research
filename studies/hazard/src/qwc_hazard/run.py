# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Runner. `validate`: fit on train, evaluate 2023 (sanity only). `test`: refit on train+validation,
evaluate 2024-2025 ONCE (refuses to run twice; lock file results/test_run_lock.json).

python -m qwc_hazard.run validate|test
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from . import pipeline as P
from .models import Hazard, bootstrap_delta, cstat_blocks, cvalue, ibs, q90_coverage

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
N_SURR = 20
MS = lambda s: int(np.datetime64(s, "ms").astype("int64"))  # noqa: E731
T2023, T2024 = MS("2023-01-01"), MS("2024-01-01")
NB = len(P.BASE_NAMES)
BASE_COLS = list(range(NB))
ALL_COLS = list(range(NB + len(P.QWC_NAMES)))


def build_all():
    uni = json.loads((ROOT / "data" / "universe.json").read_text())["universe"]
    parts = {}
    for sid, sym in enumerate(uni):
        df = P.load_symbol(RAW, sym)
        assert df["t"].max() < MS("2026-01-01"), "sealed 2026 data present"
        b = P.volume_bars(df.t.to_numpy(), df.o.to_numpy(), df.h.to_numpy(), df.l.to_numpy(),
                          df.c.to_numpy(), df.qv.to_numpy(), df.tbq.to_numpy())
        arr = P.bar_arrays(b)
        variants = {"vol": arr["dv_vol"], "candle": arr["dv_candle"]}
        for r in range(N_SURR):
            rng = np.random.default_rng([1000 + r, sid])
            variants[f"s{r}"] = P.block_permute(arr["dv_vol"], b.t_end, rng)
        base = None
        for name, dv in variants.items():
            ep = P.build_episodes(b, arr, dv, sid)
            if base is None:
                base = {k: v for k, v in ep.items() if k != "X"}; base["X"] = {}
            else:
                assert len(ep["T"]) == len(base["T"])
            base["X"][name] = ep["X"]
        parts[sym] = base
        print(f"{sym}: bars={b.n} episodes={len(base['T'])}", flush=True)
    out = {k: np.concatenate([parts[s][k] for s in uni]) for k in ("T", "t_origin", "t_res", "sym")}
    out["X"] = {n: np.concatenate([parts[s]["X"][n] for s in uni]) for n in parts[uni[0]]["X"]}
    out["uni"] = uni
    return out


def evaluate(d, train_mask, eval_mask, label):
    ncl = len(d["uni"])
    Te = d["T"][eval_mask]; cl = d["sym"][eval_mask]
    Ttr = d["T"][train_mask]
    res = {"n_train": int(train_mask.sum()), "n_eval": int(eval_mask.sum()), "events_eval": int((Te <= P.J).sum()),
           "n_instruments": ncl, "models": {}}
    blocks = {}

    def run(name, cols, var):
        Xtr = d["X"][var][train_mask]; Xe = d["X"][var][eval_mask]
        S = Hazard(cols).fit(Xtr, Ttr).survival(Xe)
        conc, comp = cstat_blocks(S, Te, cl, ncl)
        blocks[name] = (conc, comp)
        res["models"][name] = {"C": cvalue(conc, comp), "IBS": ibs(S, Te), "q90_cov": q90_coverage(S, Te)}
        print(label, name, res["models"][name], flush=True)

    run("M0", [], "vol"); run("M1", BASE_COLS, "vol"); run("M2", ALL_COLS, "vol"); run("M2c", ALL_COLS, "candle")
    sur = []
    for r in range(N_SURR):
        run(f"M3_{r}", ALL_COLS, f"s{r}")
        sur.append(res["models"][f"M3_{r}"]["C"] - res["models"]["M1"]["C"])
    d2 = res["models"]["M2"]["C"] - res["models"]["M1"]["C"]
    bs = bootstrap_delta(*blocks["M2"], *blocks["M1"], ncl)
    bs_c = bootstrap_delta(*blocks["M2c"], *blocks["M1"], ncl)
    sur = np.array(sur)
    t = (d2 - sur.mean()) / (sur.std(ddof=1) + 1e-12)
    p_t = float(1 - stats.t.cdf(t, N_SURR - 1))
    p_rank = float((1 + (sur >= d2).sum()) / (1 + N_SURR))
    res["dC_M2_M1"] = d2
    res["dC_CI95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res["dC_M2c_M1"] = res["models"]["M2c"]["C"] - res["models"]["M1"]["C"]
    res["dC_M2c_CI95"] = [float(np.percentile(bs_c, 2.5)), float(np.percentile(bs_c, 97.5))]
    res["surrogate_dC"] = sur.tolist()
    res["surrogate_mean"] = float(sur.mean()); res["surrogate_sd"] = float(sur.std(ddof=1))
    res["real_minus_surr"] = float(d2 - sur.mean()); res["t"] = float(t); res["p_t"] = p_t; res["p_rank"] = p_rank
    crit = {"dC>=0.02": bool(d2 >= 0.02), "CI_low>0": bool(res["dC_CI95"][0] > 0),
            "real>surr": bool(res["real_minus_surr"] > 0), "p_t<0.01": bool(p_t < 0.01)}
    res["criteria"] = crit
    res["verdict"] = "PASS" if all(crit.values()) else "FAIL"
    return res


def main(mode: str):
    RES.mkdir(exist_ok=True)
    lock = RES / "test_run_lock.json"
    if mode == "test" and lock.exists():
        sys.exit("test already run once; refusing")
    t0 = time.time()
    d = build_all()
    print(f"built in {time.time() - t0:.0f}s; episodes={len(d['T'])}", flush=True)
    if mode == "validate":
        tr = (d["t_origin"] < T2023) & (d["t_res"] < T2023)
        ev = (d["t_origin"] >= T2023) & (d["t_origin"] < T2024)
    else:
        git = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if git:
            sys.exit("working tree not clean; commit code before the one test run")
        tr = (d["t_origin"] < T2024) & (d["t_res"] < T2024)
        ev = d["t_origin"] >= T2024
    res = evaluate(d, tr, ev, mode)
    res["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    res["universe"] = d["uni"]
    res["runtime_s"] = time.time() - t0
    (RES / f"{mode}.json").write_text(json.dumps(res, indent=1))
    if mode == "test":
        lock.write_text(json.dumps({"commit": res["commit"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(json.dumps({k: v for k, v in res.items() if k not in ("surrogate_dC",)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
