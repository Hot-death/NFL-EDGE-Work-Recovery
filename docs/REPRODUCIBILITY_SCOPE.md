# Reproducibility scope

This public release documents the executed analysis pathway while respecting third-party data-use restrictions.

The study includes development-only information-block comparisons, a locked 2021 temporal holdout, hierarchical Student-t inference, individual-slope reliability analyses, ecological pressure associations, independent 2022 replication, and pooled secondary synthesis.

## Three evidence classes in this repository

1. **Recovered executable historical code** — preserved under `code/` and `code/recovered_historical/`.
2. **Independently re-executed deterministic checks** — preserved under `audit/cleanroom_reexecution/`.
3. **Frozen aggregate outputs** — used where the exact historical runner was not recovered; publication-facing values are stored under `results/`.

These classes are intentionally separated. A frozen aggregate output is not represented as an independently re-executed result.

## Unit boundary

NFL Big Data Bowl tracking speed is native yards per second. Absolute speed-derived manuscript quantities are reported in SI units using `1 yard = 0.9144 m`. A late audit identified several native-scale contrasts that had been labelled as m/s; the deterministic corrections are recorded in `audit/UNIT_AND_EXECUTION_CORRECTION_MAP.csv`. Predictive RMSE/MAE values already converted to SI were not converted again.
