# SPDX-License-Identifier: Apache-2.0
"""Test configuration: a random secret per session, no database needed."""
import os
import secrets

os.environ.setdefault("QWC_SECRET_KEY", secrets.token_hex(32))


def synthetic_ohlcv(seed: int = 20260715, n: int = 20000, sub: int = 12, linked: bool = True) -> dict:
    """Driftless heavy-tailed walk. ``linked``: volatility clusters and volume follows it.

    The acceptance gates are expected to pass a linked series and to refuse an unlinked one.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    log_vol = np.zeros(n)
    shock = rng.normal(0, 0.25, n)
    for i in range(1, n):
        log_vol[i] = 0.95 * log_vol[i - 1] + shock[i]
    sigma = 0.0012 * np.exp(0.5 * log_vol - 0.16) if linked else np.full(n, 0.0012)
    steps = rng.standard_t(5, (n, sub)) * sigma[:, None]
    path = 30000.0 * np.exp(np.cumsum(steps.ravel()).reshape(n, sub))
    close = path[:, -1]
    open_ = np.concatenate([[30000.0], close[:-1]])
    return {
        "open": open_,
        "high": np.maximum(path.max(axis=1), open_),
        "low": np.minimum(path.min(axis=1), open_),
        "close": close,
        "tick_volume": np.exp(6 + 0.6 * log_vol + rng.normal(0, 0.3, n)),
    }


def _write_synthetic_series() -> None:
    """Write the series used by the store and API tests; no exchange data is shipped."""
    import csv
    from pathlib import Path

    path = Path(__file__).parent / "data" / "synthetic_calib.csv"
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True)
    d = synthetic_ohlcv()
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", *d])
        for i, row in enumerate(zip(*d.values())):
            w.writerow([(1577836800 + 3600 * i) * 1000, *(f"{v:.6f}" for v in row)])
    os.replace(tmp, path)


_write_synthetic_series()
