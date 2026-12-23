# What is withheld in this study, and what that means for reproduction

Three functions in `src/qwc_hazard/pipeline.py` raise `NotImplementedError`: `density_weight`, `calculate_pom` and
`qwc_bar_features`. They come from my earlier engine and derive from third-party work that I have no right to publish
(see `AUTHORSHIP.md`). The matching parameter block of `prereg.json` is replaced by a note.

| Item | Status |
|---|---|
| Protocol, universe, data manifest, split, metrics, pass criteria | public |
| Baseline models M0 and M1, ZigZag events, volume bars, evaluation | code public; the feature builder calls the withheld functions, so the full pipeline does not run as released |
| Models M2, M3 and M2c (with the tested features) | results public, **not reproducible from this repository** |
| Verdict | **FAIL**, reported in full in `RESULTS.md` |

Status: `NEGATIVE_RESULT`, reported by the author, not independently reproducible in full. The private originals are identified
by SHA-256 in `EXPORT_MANIFEST.json`.

The failure concerns my features, parameters and event definition. It is not a test of anyone else's theory.
