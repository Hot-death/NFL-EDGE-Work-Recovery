# Unit and execution amendment

A pre-release provenance audit identified two reporting issues that were corrected before public release.

## Native speed scale

NFL tracking speed is native yards per second. The following publication-facing elapsed-time contrasts required deterministic multiplication by 0.9144 to express them in m/s:

- 2021 final Bayesian P75–P25 contrast: +0.0431 m/s (95% CrI +0.0240 to +0.0625).
- 2021 harmonized contrast: +0.0252 m/s (95% CI +0.0117 to +0.0387).
- 2022 independent contrast: +0.0126 m/s (95% CI −0.0016 to +0.0268).
- Pooled secondary contrast: +0.0185 m/s (95% CI +0.0090 to +0.0281).
- Supplementary Table S10 between-drive reset: W1–5 −0.142 m/s (95% CI −0.227 to −0.057); W6–8 −0.134 m/s (95% CI −0.239 to −0.028).

Predictive RMSE and MAE values were already SI-converted and were not converted again. Dimensionless quantities such as odds ratios, probabilities, R², calibration slope, R-hat, ESS and p values are unaffected.

## Bayesian execution engine

The recovered final Stage 2E Bayesian runner uses Python/PyMC, not CmdStanR/CmdStan. The exact PyMC version was not retained. Broader project records mentioning CmdStan therefore remain historical environment context only and are not used as evidence for the final Stage 2E execution engine.
