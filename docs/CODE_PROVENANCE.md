# Code provenance and release scope

This repository is an analysis-provenance and partial computational reproducibility archive for the NFL EDGE repeated-pass-rush study.

## Recovered executable historical code

The audited archives contain executable code for cohort/leakage auditing, preprocessing validation, external-data augmentation QA, functional-history/FPCA construction, Stage 2B holdout input checking and holdout reconstruction, the Stage 2B locked M2 main runner, the Stage 2E final hierarchical Student-t refit and split-half reliability models, and several Stage 2J construction/replication analyses. Exact recovered historical files are preserved under `code/recovered_historical/`.

## Recovered but not independently end-to-end executable

The Stage 2B locked M2 main runner imports `run_canonical_gam_support.py`; that helper was not recovered. The runner is therefore preserved as provenance but exact locked-M2 refitting is not claimed.

The Stage 2E final Bayesian runner is recovered with its priors, likelihood, sampler settings and random seed. It imports PyMC and `arviz_stats`; the exact historical PyMC version and a local `legacy_arviz` compatibility directory were not retained. The clean-room audit reproduced the deterministic Stage 2E design manifest, but did not re-run the historical MCMC fit.

## Frozen-output-only layers

The exact Stage 2D primary ecological Bayesian runner, Stage 2J predictive Ridge+spline replication runner, and Stage 2K pooled-synthesis runner were not recovered. Their manuscript-facing aggregate results are retained, but no newly written replacement is presented as the historical executed code.

## Public-release cleaning

No row-level third-party-derived analytical datasets are redistributed. Public cleaning removes cache files and operational traces but does not intentionally change analytical estimands, split rules, thresholds, or publication-facing aggregate results. Unit corrections are documented separately and are deterministic.
