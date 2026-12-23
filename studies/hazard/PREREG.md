# PREREG: QWC-hazard minimal honest experiment (frozen before any data)

Full machine-readable protocol: `prereg.json` (authoritative). Summary:

- Hypothesis: signed-volume QWC features on volume bars improve the forecast of the number of volume bars
  until the next confirmed causal ZigZag (2*ATR14) extreme beyond baselines.
- Data: Binance spot 1h klines (data.binance.vision), USDT pairs, 2020-01..2025-12. 2026 SEALED.
  Universe: first 36 qualifying (all 72 months present) of a fixed candidate list in prereg.json
  (ordered by approximate liquidity from memory, not computed). Survivorship bias: disclosed.
- Volume bars: V = 1/8 of the 30-day past median of daily quote volume. dv = (2*taker_buy - volume)/volume.
  Secondary variant: candle POM dv.
- Event/target: confirmed ZigZag reversals, target T = volume bars from confirmation to the next extreme,
  horizon 60 (censored). Features only from bars <= origin c.
- Models: M0 time-only hazard; M1 baselines; M2 = M1 + QWC (fixed parameters, no fitting);
  M3 = M2 on block-permuted dv (20 repeats); M2c candle-POM secondary. Logistic discrete hazard, C=1.
- Split: train 2020-2022, validation 2023 (sanity only), test 2024-2025 read once.
- PASS (all, on test): dC(M2-M1) >= 0.02; cluster-bootstrap (instruments, 1000) 95% CI lower bound > 0;
  real dC minus mean surrogate dC > 0 with one-sided t(19) p < 0.01.
- Clarification fixed now: with 20 repeats an empirical rank p cannot be below 0.048, hence the t-test.
- Even PASS = timing predictability, not profit, not direction. Not investment advice.
