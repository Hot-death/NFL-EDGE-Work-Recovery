# Reproducibility status

## What is recovered and suitable for public release

- Gate-level cohort/covariate and leakage auditing code.
- Development preprocessing/validation re-freeze code.
- External-data augmentation QA code.
- Frozen Stage 2A model configuration.
- Functional-history / FPCA builder and its deterministic orientation rule.
- Final manuscript tables and Supplementary Tables S1–S14 as non-restricted CSV exports.
- Final claim registry tied to the submission-ready manuscript.
- Known software-version records and source-file provenance hashes.

## Canonical artifacts not recovered in the audited archive

The following were not present in the canonical artifacts available for the public-release audit:

1. the exact final GAM-M2 runner and serialized model/preprocessing object;
2. the exact final hierarchical Student-t M6 runner;
3. the complete final Bayesian prior hyperparameters;
4. a complete historical R `sessionInfo()` / package lock for every final analysis;
5. a single authoritative raw-to-final orchestration script.

These items are intentionally **not recreated by inference**. Reconstructing an analytically similar model would not prove reproduction of the executed model.

## Appropriate repository claim

Use: **analysis provenance and partial computational reproducibility archive**.

Do not use: **complete raw-data-to-final-manuscript reproducibility** until the missing canonical model runners and environment records are recovered and a clean-room end-to-end rerun is passed.

## What can currently be verified

The released aggregate tables permit direct verification of manuscript numerical claims. The recovered scripts permit audit of cohort, leakage, preprocessing, external-data QA, and functional-history construction logic. The release validation script checks that key final claims and exported tables remain internally consistent.
