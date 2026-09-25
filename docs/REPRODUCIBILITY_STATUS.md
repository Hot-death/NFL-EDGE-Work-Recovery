# Reproducibility status

## Current classification

**Analysis provenance and partial computational reproducibility archive.**

The repository does not claim complete raw-data-to-final-manuscript reproduction.

## Clean-room checks completed

The 2026-09-25 clean-room audit verified the canonical Stage 2B/2D/2E/2J/2K archive hashes, compiled recovered Python code, executed the Stage 2B holdout release-input gate, reconstructed the Stage 2B holdout master from recovered logic, and reproduced the deterministic Stage 2E design manifest.

Key re-executed checks included:

- Stage 2B release gate: 4,196 holdout pairs, 199 players, 22 unseen players, 88 unseen-player pairs, weeks 6–8, and zero duplicate keys.
- Stage 2B reconstructed holdout: 4,196 rows, 199 players, 42 games, weeks 6–8, zero duplicate keys, and primary M2 reconstruction-core parity passed.
- Stage 2E deterministic design manifest: all audited manifest fields matched, including n=12,086, p=24, 245 players, 122 games, feature names, outcome scaling, recovery distribution summaries, spline rank and weeks.

## Remaining limits

1. `run_canonical_gam_support.py` was not recovered, so the historical Stage 2B locked-M2 prediction fit cannot be executed exactly from this repository alone.
2. The Stage 2E final Bayesian and reliability runners are recovered, but the exact historical PyMC version and the local `legacy_arviz` compatibility layer were not retained; the clean-room audit therefore stopped at deterministic design parity rather than claiming byte-identical MCMC reproduction.
3. The Stage 2D primary ecological Bayesian execution runner was not recovered.
4. The Stage 2J predictive Ridge+spline execution runner was not recovered.
5. The Stage 2K pooled-synthesis execution runner was not recovered.
6. Third-party raw and row-level derivative data are not redistributed.

## Appropriate claim

The released aggregate tables can be checked directly against the manuscript. Recovered code supports audit of major construction and modelling steps, and clean-room deterministic checks establish important pathway parity. Analyses whose exact runner was not recovered are represented by frozen aggregate outputs and provenance records rather than reconstructed code.
