# Aggregate result provenance

Files under `results/` are publication-facing, non-row-level exports aligned to the corrected manuscript. They are the authoritative public result layer for this release.

Several historical stage outputs were created on the NFL tracking native speed scale (yards/s) despite field names that included `_mps`. Rather than redistribute ambiguous historical stage exports as publication-ready values, this repository preserves their source hashes/provenance and publishes corrected SI-facing aggregate tables. The deterministic amendment is documented in `docs/UNIT_AND_EXECUTION_AMENDMENT.md` and `audit/UNIT_AND_EXECUTION_CORRECTION_MAP.csv`.

Predictive RMSE/MAE values in the manuscript-facing tables were already SI-converted and were not converted again.
