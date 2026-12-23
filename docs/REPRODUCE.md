# How to reproduce

```bash
python -m venv .venv && . .venv/bin/activate      # Python 3.12 or newer
pip install -e ".[server,experiments,dev]"
python -m pytest -q
```

The tests need no network, no database and no exchange data; the series they use is generated.

## Experiments

| Experiment | Command | Data you must supply |
|---|---|---|
| Gate A-E, threshold transfer and abstention | `python scripts/research/bench/qwc_tsb_ad_gate_b.py --help` (also `_a`, `_b_pool`, `_c`, `_d`, `_e`) | TSB-AD repository and the TSB-AD-U data set, from their authors |
| Stratified pool of B and E | `python scripts/research/bench/qwc_gate_be_pool.py --help` | the two result files above |
| Gate F, G, H, option smiles | `python scripts/research/bench/qwc_lprice_vs_market.py --help` (also `qwc_gate_g_...`, `qwc_gate_h_...`) | option quotes and daily closes; not redistributed |
| W1.1 variance forecast, W1.3 change detection, W2.2 cross-domain | `python scripts/research/vol/w13_lshift_vs_bocpd.py` | `data/research/*.csv`, `data/research/nonfin/*.csv` (column `close`; see each script) |
| W1.2 amplitude ceiling | `python scripts/research/vol/w12_acp_vs_trivial.py` | same data and a running service |
| H1, H1-real, H6, H9, H10, W2.1, lead time, benchmark of the full engine | `python scripts/research/vol/h1_real_changes.py` and the neighbouring files | same data |
| NAB, SKAB | `python scripts/research/bench/fetch_nab.py`, then `r4_nab_benchmark.py` (`fetch_skab.py`, `r5_skab_benchmark.py`) | downloaded from their authors |
| Credit risk R1-R3 | `python scripts/research/credit/fetch_credit_panel.py`, then `r1_...`, `r2_...`, `r3_...` | downloaded from the providers |

Set `PYTHONPATH=src/python` if you do not install the package. The weather panel is included. Market and benchmark
data belong to their providers and are not included. Scripts of the first series (July 2026: `a2_*`, `c_*`, `sprint1_*`, `theory_*` and
others) are published for transparency; most of them read a data panel that has been lost and will not run as they are.

## Exact commands for the threshold-transfer gates

```bash
git clone https://github.com/TheDatumOrg/TSB-AD && git -C TSB-AD checkout e0975a5
curl -LO https://www.thedatum.org/datasets/TSB-AD-U.zip
# sha256 of the archive used here: 0c47020d3423723c70773736dbd800369f2b487328becbf339450d1ae5020961
unzip -q TSB-AD-U.zip -d TSB-AD/Datasets
export T="--tsb-root TSB-AD --dataset-dir TSB-AD/Datasets/TSB-AD-U" B=scripts/research/bench
python $B/qwc_tsb_ad_gate_b.py --help       # three runs: seeds 20260820, 20260821, 20260823
python $B/qwc_tsb_ad_gate_b_pool.py --run B1.json --run B2.json --run B3.json --prefer B3.json --out pool.json
python $B/qwc_tsb_ad_gate_c.py $T --run B1.json --run B2.json --run B3.json --prefer B3.json --seed 20260824 --out C.json
python scripts/analysis/domains.py && python scripts/figures/make_figures.py
```

| Run | Seed | Pairs | Calibration / target series per family |
|---|---|---:|---|
| B1 | 20260820 | 40 | 2 / 3 |
| B2 | 20260821 | 80 | 3 / 4 |
| B3 | 20260823 | 200 | 3 / 4 |

The gates take one to two minutes each on a laptop; Gate C a few minutes; Gate A about two hours on one core.

## Experiments that need the service

Start the server as described below and set `QWC_API_URL` and `QWC_API_KEY_FILE` (a file that holds one key).

## Status words

- **Recorded**: a result file exists. Most records do not name their data, script and query (`provenance-missing`), so
  they must not be cited as reproduced.
- **Rechecked**: a later run under a protocol frozen in advance. A failed recheck overrides the original verdict.
- **Reproduced**: somebody else ran the public code and got the stated outcome. There are none yet.

## Server

```bash
export QWC_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export QWC_DATABASE_URL=postgresql+asyncpg://localhost:5432/qwc     # credentials only through the environment
python -m server.cli.manage migrate-db
python -m server.cli.manage create-key --tenant demo
uvicorn server.app_v3:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health
```

The server refuses to start without a secret of at least 32 characters. API keys are stored only as keyed hashes. Put TLS and
rate limiting in front of it before exposing it to a network.
