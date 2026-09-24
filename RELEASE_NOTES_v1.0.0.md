# Release notes — v1.0.0

## Scope

First public archival release of the NFL EDGE repeated-pass-rush analysis provenance and partial computational reproducibility repository.

## Included

- Audited cohort/leakage, preprocessing, external-data QA, and functional-history/FPCA scripts.
- Latest recovered frozen Stage 2A configuration (v1.3), with v1.2 retained for provenance.
- Final non-restricted main and supplementary aggregate tables.
- Claim registry aligned to the submission-ready manuscript.
- Known R/Python/CmdStan software-version records.
- Data-access and redistribution boundaries.
- Ordered final analysis runbook.
- SHA256 manifest and public-release validation script.

## Important reproducibility boundary

The exact final GAM-M2 runner/model object, exact final hierarchical Student-t M6 execution runner with complete final priors, and a complete historical R package/session lock were not recovered from the audited canonical archive. They were not recreated or inferred.

Therefore this release supports **analysis provenance and partial computational reproducibility**. It does not claim complete raw-data-to-final-manuscript reproduction.

## Data

Raw NFL Big Data Bowl, PFF, Kaggle, nflverse, or other third-party row-level source files are not redistributed.

## Validation

The release candidate passes:
- Python syntax compilation for all public `.py` files;
- aggregate-result consistency checks against final Supplementary Tables S4, S5, S7, S8, S12, S13, and S14;
- final-claim registry checks;
- public-trace scan for local paths, credentials, and internal assistant/workflow references;
- SHA256 manifest generation.

## Zenodo

Create the Zenodo record only after the GitHub repository matches this release candidate and the GitHub tag/release `v1.0.0` has been created.
