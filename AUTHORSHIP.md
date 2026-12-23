# Authorship, prior work and boundaries

This file states what is mine, what is not, and what was left out for that reason.

## My work (released here)

| Part | Path |
|---|---|
| Measured-distribution library: readout, calibration, laws, acceptance gates, diagnostics | `src/python/neozork/qwc_v3/` |
| HTTP service (FastAPI), API-key handling | `server/` |
| Experiment scripts, protocols and verdicts | `scripts/research/`, `docs/proofs/hist/` |
| Preregistered reversal-timing study: design, baselines, evaluation, results | `studies/hazard/` |

The library imports nothing from my earlier engine. `readout.py` uses one public anchor rule with one parameter.

## Prior work that inspired me (not mine, not released)

I first thought about markets in the language of waves because of the publications of **Gregory Chernizer, Ph.D.**
I cite his published chapter as inspiration:

> G. Chernizer, "Financial Markets Dynamic Distribution Function, Predictability and Investment Decision-Making
> (FMDDF)", in: H. Takayasu (ed.), *Practical Fruits of Econophysics*, Springer, Tokyo, 2006, pp. 126-130.
> https://doi.org/10.1007/4-431-28915-1_22

- His theory, its terms, formulas and constants belong to him. I do not claim, restate or distribute them.
- An earlier engine of mine built on ideas from his work. It is **not** part of this release, and neither is any
  function that derives from it.
- He has not reviewed or endorsed this work.
- No result here, positive or negative, is a test of his theory.

## Withheld for this reason

- The complete first-generation engine and its indicators, tests and reference outputs.
- Three feature functions of the reversal-timing study: see `studies/hazard/WITHHELD.md`.
- Entries of my statistics catalogue that name or implement his constructions. The catalogue is not in this release.

## Known methods by other authors

The following are standard and are not my contribution: empirical quantiles, Wasserstein distance, split and adaptive
conformal prediction, the variance-ratio, Ljung-Box, D'Agostino and Mann-Whitney tests, the Hill estimator, HAR-RV, EWMA,
CUSUM, Page-Hinkley, Bayesian online change-point detection, the Population Stability Index, the Lamperti transform,
subordination, and the link between the heat equation and the free Schroedinger equation. Each is credited where it is used.

If you believe that something here belongs to someone else, please open an issue. I will check it and correct or remove it.
