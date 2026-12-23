# RESULTS: QWC-hazard minimal honest experiment

Protocol frozen in commit 103495b (2026-11-13 19:19:15 +0200), before any data. Code frozen at 3c9d763
(validation results committed in 3305479); test run exactly once on commit 3305479 (lock: results/test_run_lock.json).
Data: Binance spot 1h klines, 36 USDT pairs, 2020-01..2025-12 (2026 sealed, never downloaded), SHA-256 in MANIFEST_SHA256.json.

## Sample
36 instruments, 40,145 episodes (2020-02..2025-12) (volume-bar legs with a confirmed ZigZag 2*ATR reversal). Test (origin 2024-2025): 13,328 episodes,
13,313 events, 36 clusters; train for the test run (2020-2023, purged): 26,781 episodes.

## Test (2024-2025), read once
| Model | C^td | IBS | q90 coverage (nominal 0.90) |
|---|---|---|---|
| M0 time-only hazard | 0.5000 | 0.08053 | 0.902 |
| M1 baselines | 0.5185 | 0.08044 | 0.908 |
| M2 M1 + QWC (volume dv) | 0.5182 | 0.08049 | 0.908 |
| M3 M2 on 20 block-permuted dv (mean) | 0.5177 | 0.08048 | 0.909 |
| M2c M1 + QWC (candle POM dv), secondary | 0.5197 | 0.08047 | 0.907 |

- dC(M2-M1) = -0.0003, 95% CI (cluster bootstrap over instruments, 1000) [-0.0042, +0.0037].
- Surrogates: mean dC = -0.0007, sd 0.0009; real minus surrogate = +0.0004; t = 0.47, one-sided p(t, 19 d.o.f.) = 0.32 (rank p = 0.38).
- Secondary M2c-M1: dC = +0.0012, CI [-0.0049, +0.0071].

Criteria: dC >= 0.02 NO; CI lower bound > 0 NO; real > surrogate YES (by 0.0004, not significant); p < 0.01 NO.

## Verdict: FAIL
Validation 2023 (sanity only, nothing tuned): M1 0.5097, M2 0.5179, dC = +0.0082 CI [0.0032, 0.0135], surrogate mean +0.0024, p = 0.0015, M2c dC = +0.0225;
also FAIL (dC < 0.02). The small validation gain vanished on the test period.

## What it means / does not mean
- On this universe and these pre-set parameters, signed-volume QWC features give no usable improvement in forecasting the
  number of volume bars to the next confirmed ZigZag extreme beyond simple baselines. Even the baselines barely beat
  chance (C ~ 0.52): the timing of the next reversal is almost unpredictable from these inputs.
- It does NOT refute QWC in general (other targets, fitted alpha, other event definitions, other markets were not tested),
  and a PASS would only have meant timing predictability, not profit and not direction. Not investment advice.

## Deviations from the preregistration (honest list)
1. Execution priority: `taskpolicy -b` was dropped (the machine had load average 70-220 from other jobs and the background policy starved the process); plain `nice -n 5`, one process. No effect on numbers.
2. Candidate list: EOS, FTM, WAVES, MATIC, BTT, OMG, NANO, XMR (and others) failed the 72-month rule; the first 36 qualifying pairs were taken as prereg prescribes (list in UNIVERSE.json). Ranking by liquidity was from memory, not data. Survivorship bias remains.
3. Two code bugs were fixed before any run on real data, in tests on synthetic series: NaN propagation through cumulative sums at warm-up bars, and the C^td treatment of events at T=J against censored episodes (both only affect the pre-run implementation, not the protocol).
4. The validation run also computed the 20 surrogates (dry run of the full pipeline); not a protocol change.
5. Process incident: the first prereg commit attempt landed in a Monte-Neo worktree because the tooling could not create the target folder and the command chain continued in the cwd. It was reset locally (never pushed, nothing public changed) and re-committed in this repository. Prereg content is byte-identical.
6. Trailing episodes (last pivot of each series, unresolved at end of data) are dropped, as prereg describes.
Number of model fits at test time: M0, M1, M2, M2c + 20 M3 = 24, as preregistered.
