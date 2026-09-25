# Software provenance

Software records are separated into historical execution evidence and later verification environments.

## Historical final Stage 2E Bayesian execution

The recovered canonical Stage 2E runners import **PyMC** and `arviz_stats`. The full W1–W8 refit uses four chains, 1,000 tuning iterations, 1,000 retained draws per chain, `target_accept=0.9`, and seed `20260924`. The exact PyMC version and the local `legacy_arviz` compatibility directory were not retained. No version is inferred or invented here.

## R

R 4.5.3 is documented for figure generation and selected reporting workflows. The recovered Figure 3 source can be executed with R 4.5.3 and base graphics.

## Deterministic clean-room verification environment

The 2026-09-25 deterministic clean-room checks used Python 3.12.10 with NumPy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, SciPy 1.18.1 and pyarrow 25.0.1 in the selected verification environment. This is a verification environment, not a claim about the exact historical Stage 2E MCMC runtime.

## CmdStan / EBM records

Older project environment records mention CmdStanR/CmdStan and `interpret`. Those records establish that the software existed in broader project environments; they do not establish that the recovered final Stage 2E Bayesian fit used CmdStan or that an EBM was executed in the final analysis. Accordingly, CmdStanR/CmdStan and `interpret` are not listed as required final-analysis dependencies in this public release.
