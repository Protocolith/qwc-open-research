# Quantum Wave Core (QWC): open research record

Code, HTTP service, protocols and results of my research on describing time series by a measured distribution. **All 91 result
records are here, including the tests that failed.** Start with the failures; they define where the method should not be used.

> Not a trading system, not investment advice, not quantum computing. The name is historical; everything runs on ordinary
> computers.

![Share of transferred thresholds that stay usable](docs/figures/fig1_threshold_transfer.svg)

## What the records say today

| Question | Recorded outcome |
|---|---|
| Does it detect anomalies on public benchmarks? | **No.** NAB standard score 9.45; a random detector averages 10.14. SKAB: rank 10 of 12. |
| Does one alarm threshold carry to another sensor family? | **Partly.** TSB-AD, 237 pairs: usable in 34.2 % against 19.8 % for a range check. The strict preregistered verdict was only *partial*, because false-alarm drift did not improve. |
| Can it tell when not to trust itself? | **Often.** 132 held-out pairs: flagged 58.1 % of bad transfers and 8.7 % of good ones. |
| Does it find changes that occur naturally, not planted ones? | **No advantage.** On 33 non-financial series significantly worse than the best standard detector. |
| Is one configuration as good as an oracle in every domain? | **Not confirmed.** It looked so on 12 domains; the recheck on a larger set failed. |
| Does it predict that a deployed model has broken? | **No.** Rank correlation 0.15 against 0.54 for the Population Stability Index. |
| Does it forecast volatility better than HAR-RV? | **No.** Parity; a plain EWMA beats both. |
| Does it time market reversals? | **No.** Preregistered test failed (36 pairs, 13,328 test episodes). |
| Does it price options better than the market? | **No.** Better than a flat Gaussian, far worse than yesterday's smile. |

All 91 records with their status: [docs/LEDGER.md](docs/LEDGER.md).

## Not only trading: the domains

The threshold-transfer test uses TSB-AD-U, a public benchmark collected by others. **225 of its 237 pairs contain no financial
series**; on those the threshold stays usable in 74 cases (32.9 %) against 44 (19.6 %) for a range check. By domain of the target:

![Usable thresholds by domain](docs/figures/fig2_domains.svg)

This breakdown was made after the results were known. The groups are small, so read it as a description and not as nine separate
findings. On synthetic data the range check is better.

A second set of tests plants a change in 12 domains: finance, ten weather and climate variables, and weather stations.

![Twelve domains, planted changes](docs/figures/fig3_cross_domain.svg)

| Domain | Data | Where it is used |
|---|---|---|
| Medicine (ECG, sleep) | LTDB, MITDB, SVDB, SED | Gates A-E |
| Servers and facilities | SMD, Exathlon, Power | Gates A-E |
| Web services | IOPS, WSD, NEK | Gates A-E |
| Spacecraft and industrial sensors | SMAP, MSL, SWaT, CATSv2, SKAB | Gates A-E, R5 |
| Human motion | Daphnet, OPPORTUNITY | Gates A-E |
| Ocean, weather, climate | TAO, Open-Meteo, NCEI | Gates A-E, H1, H9, W2.1, W2.2 |
| Seismology and solar activity | public catalogues | early series |
| Finance, credit | TSB-AD Stock, daily closes, credit indices | all series |

## The two results that limit the method

![Planted against natural changes](docs/figures/fig4_planted_vs_natural.svg)

![Public benchmarks](docs/figures/fig5_public_benchmarks.svg)

## One rule that may be useful in practice

![Abstention without labels](docs/figures/fig6_abstention.svg)

Look only at how often the detector fires on the first 500 unlabelled points of the new series. If that rate is far from the target,
do not trust the transferred threshold.

## Has it been reproduced?

I reran the experiments whose data I still have from this public code on 23 December 2026. The complete list, including mismatches, what was not
rerun and what can no longer be checked, is in [docs/RERUNS.md](docs/RERUNS.md). A rerun by the author shows that the code produces the numbers. It is **not** an independent
replication, and that is the most useful contribution anyone could make.

## Contents

| Path | What |
|---|---|
| `src/python/neozork/qwc_v3/` | the library (numpy only) |
| `server/` | FastAPI service over the library |
| `scripts/research/` | experiment scripts |
| `scripts/figures/`, `scripts/analysis/` | every figure and the domain table, drawn from the records |
| `data/research/nonfin/` | 30 weather and climate series (Open-Meteo, CC BY 4.0) |
| `docs/proofs/hist/` | result records |
| `studies/hazard/` | preregistered reversal-timing study (failed) |
| [AUTHORSHIP.md](AUTHORSHIP.md) | what is mine, what inspired me, what is withheld |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | commands, data, status words |
| [docs/RERUNS.md](docs/RERUNS.md) | what was rerun and how it compared |
| `EXPORT_MANIFEST.json` | SHA-256 of every file and of its private original |

## Quick start

```bash
pip install -e ".[server,dev]" && python -m pytest -q
```

```python
import numpy as np
from neozork.qwc_v3.shift import distribution_drift, drift_zscore

x = np.cumsum(np.concatenate([np.random.normal(0, 1, 8000), np.random.normal(0, 4, 8000)]))
index, drift = distribution_drift(x, window=500, step=100)
print(index[np.argmax(drift)], drift_zscore(drift).max())   # the change is near 8000
```

## Papers

Preprints, not peer reviewed.

1. **Measure First, Claim Second: A Distribution-Based Instrument for Time Series and Its Limits.** <https://doi.org/10.5281/zenodo.25560500>
2. **One Alarm Threshold, Many Sensors: Scale-Free Shape Comparison with Label-Free Abstention.** <https://doi.org/10.5281/zenodo.25560516>
3. **What Did Not Survive: Failed Tests, Corrections and Lost Data in a One-Person Research Project on Time Series.** <https://doi.org/10.5281/zenodo.25560523>

Software archive: <https://doi.org/10.5281/zenodo.25560531>

Related tools by the same author: [Monte-Neo](https://github.com/NeoZorK/Monte-Neo) (backtest verifier) and
[Protocolith](https://github.com/Protocolith/protocolith) (hash-chained ledger for trial records). All papers with BibTeX:
[neozork.github.io/publications](https://neozork.github.io/publications.html).

## Prior work

The wave vocabulary that started this project was inspired by the publications of Gregory Chernizer, Ph.D. His theory belongs to
him and is not included. See [AUTHORSHIP.md](AUTHORSHIP.md).

## License

Code: Apache-2.0. Records and documentation: CC BY 4.0. Author: Rostyslav Shcherbyna, independent researcher,
[ORCID 0009-0000-3773-5789](https://orcid.org/0009-0000-3773-5789).
