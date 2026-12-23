# Reruns of 23 December 2026

I ran the experiments again from the code in this repository, with the same seeds and with the data I still have, and compared the output with
the results stored between July and September 2026. This is a check of the **code**. It is not an independent replication: the author, the code
and the data are the same.

The rerun outputs are in [`reruns/2026-12-23/`](reruns/2026-12-23/). For Gates A-E you can repeat the comparison yourself:

```bash
python scripts/analysis/compare_reruns.py                 # my rerun against the records
python scripts/analysis/compare_reruns.py path/to/yours   # your rerun against the records
```

"Identical" below means equal as stored, to the last digit, apart from time stamps, run times and text labels.

## 1. Same data: identical

| Experiment | Record | Values compared | Verdict, unchanged |
|---|---|---:|---|
| Gate A, standard anomaly detection, 350 series | `GateA-TSB-AD-U-full` | 3,150 | NO-SUPERIORITY-CLAIM (mean AUC-ROC 0.608) |
| Gate B, runs 1, 2, 3, threshold transfer | `GateB-*` | 1,339 + 2,643 + 6,653 | PARTIAL-ADVANTAGE |
| Gate B, pooled | `GateB-pooled-v2-*` | 532 | (aggregate) |
| Gate C, abstention | `GateC-abstain-signal-v2` | 1,715 | ABSTAIN-SIGNAL-WORKS |
| Gate D, model monitoring | `GateD-model-validity-signal` | 1,483 | NO-ADVANTAGE |
| Gate E, within families | `GateE-multitenant-transfer` | 4,511 | PARTIAL |
| Gates B and E, stratified pool | `GateBE-stratified-pool` | 88 | PORTABILITY-CONFIRMED-ACROSS-BOTH-REGIMES |
| NAB public benchmark | `R4-nab-public-benchmark` | 33 | FAILS-EXTERNAL-BENCHMARK |
| SKAB public benchmark | `R5-skab-regime-benchmark` | 31 | FAILS-EXTERNAL-BENCHMARK-EVEN-ON-REGIME-TASK |
| Credit VaR and ES | `R1-credit-var-vs-world` | 5,471 | NO-ADVANTAGE-VS-BEST-PRACTICE |
| Credit, short history | `R2-short-history-desk` | 4,084 | PRACTICALLY-USEFUL-BUT-NOT-OURS |
| Density against simple replacements | `H10-density-vs-replacements` | 242 | NO-IMPROVEMENT |
| Pillar C against honest baselines | `C-vs-baselines` | 121 | NOT-SIGNIFICANT |
| Is the detector generic? | `H6-detector-generic` | 28 | SPECIFIC-CHOICE-MATTERS |
| Data-quality monitoring | `H9-data-quality` | 67 | PARTIAL |
| Transfer without recalibration | `W2.1-*` | 35 | TRANSFERS-BETTER |
| Variance forecast against HAR-RV | `W1.1-*` | all | PARITY |
| Change detection against BOCPD, planted changes | `W1.3-*` | all | WINS-IN-NICHE (planted changes only; see H1-real) |

## 2. Part of the data is lost

Three NCEI weather-station files (daily TMAX, TMIN and precipitation) no longer exist on my machines. One crypto calibration file is not published.
Series that both runs share give identical numbers; averages move.

| Experiment | Recorded | Rerun | Consequence |
|---|---|---|---|
| **H1, planted changes outside finance** | gain +0.154 (n = 33) against +0.133 in finance; "directional" | +0.131 (n = 30) against +0.133 | **The verdict changes to "no difference".** The claim of a special niche outside finance is withdrawn. |
| H1-real, natural changes | refuted; gap -0.0342 | refuted; gap -0.0320, p = 0.008 | none: the method is worse than the baseline on natural changes |
| Lead time, shape increment | refuted | refuted | none |
| H7, refusal as a gatekeeper | refuted; +0.0243, p = 0.20 | refuted; +0.0214, p = 0.32 | none |
| W2.2, cross-domain matrix | 12 domains | 11 domains, all identical | none here, but the "universality" verdict printed by the script failed a later recheck; do not cite it |
| Full engine benchmark | 6 domains | 5 domains | averages differ |
| Interval efficiency, interval shape | refuted; shape wrong | same | shared series identical |
| Calibration horizon fix | still open | still open | shared series identical |
| W1.2, amplitude ceiling | precision 0.577, AUC 0.496 on 3 series; not reproduced as claimed | DAX and FTSE identical; no aggregate, the script needs 3 series | none: the advertised precision of 0.74-0.96 remains unsupported |

## 3. Cannot be checked any more

- **Dependence between assets (`C-*`, 11 records).** The original panel is lost. I rebuilt a panel on 10 August 2026. The current scripts repeat the results made on the
  rebuilt panel (6 of 8 files identical), but that says nothing about the records made on the lost one, and two files (`C_dynamics_asym`, `C_predictive`)
  differ from it. Treat all 11 as unverified.
- **First series, July 2026** (`L-*`, `Q-*`, `F-*`, clock laws and others). Most scripts read data that is lost. The code is published so that the
  method can be read, not because it still runs. Thirteen of the claims were rechecked later on other data under criteria fixed in advance: 8 passed, 5 failed (see [LEDGER.md](LEDGER.md)).

## 4. Not rerun

- **Gates F, G, H (option smiles).** They need option quotes that I cannot redistribute and did not reload for this release.
- **R3, credit model failure** (recorded verdict NO-INCREMENTAL-VALUE). The rerun had not finished when this file was written.
- **The reversal-timing study** in `studies/hazard/` (failed its preregistered test).

## Environment

Apple M1 Pro, macOS, Python 3.13, one thread per process. TSB-AD commit `e0975a5`; SHA-256 of `TSB-AD-U.zip`:
`0c47020d3423723c70773736dbd800369f2b487328becbf339450d1ae5020961`. Experiments that need the service were run against the published server with
PostgreSQL 17.

## How to add an independent replication

Run any experiment, open an issue with the output file, your platform and package versions, and say what differs. Disagreements are as
welcome as confirmations, and they will be listed here.
