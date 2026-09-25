# Public reproducibility runbook

This runbook distinguishes verification from historical refitting.

1. Obtain the original third-party datasets under their provider terms.
2. Run the recovered gate/preprocessing scripts in chronological order to reconstruct the analysis-ready inputs.
3. Use the Stage 2B input checker and holdout reconstruction scripts to verify the locked W6–W8 cohort. The clean-room target is 4,196 holdout pairs, 199 players, 22 unseen players, 88 unseen-player pairs, weeks 6–8 and zero duplicate keys.
4. Do **not** claim exact historical Stage 2B locked-M2 refitting unless the missing `run_canonical_gam_support.py` helper is independently recovered and hash-audited.
5. The recovered Stage 2E PyMC runner documents the final hierarchical Student-t model, priors and sampler settings. Its deterministic design manifest can be checked against the clean-room audit artifacts. A new PyMC refit is a parity exercise, not the original execution record, unless the exact historical environment is independently recovered.
6. Stage 2J construction/ecological/harmonized scripts are preserved, but row-level provider-derived inputs are not redistributed.
7. For Stage 2D primary ecological Bayes, Stage 2J predictive replication and Stage 2K pooled synthesis, use the released frozen aggregate outputs for manuscript verification; do not present a newly written replacement as historical code.
8. Run `python code/validate_release.py` to verify corrected publication-facing aggregate tables and claim-registry values.
9. Figure 3 can be regenerated from `code/figure_generation/figure3_v1.7/`.
