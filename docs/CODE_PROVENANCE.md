# Code provenance and release scope

This repository is the public archival release of the NFL EDGE repeated-pass-rush analysis.

## Included

The release contains recovered and audited code for cohort/leakage construction, development preprocessing, external-data augmentation quality control, and functional-history/FPCA construction; the latest recovered frozen Stage 2A configuration; aggregate final result tables; software-version records; source-version hashes; and an ordered analysis runbook.

## Not redistributed

Original NFL Big Data Bowl, PFF, Kaggle, nflverse, and other third-party source files are not redistributed here. Row-level derivatives that would effectively redistribute restricted source content are also excluded.

## Canonical execution artifacts not recovered

The audited project archive did not contain the exact final GAM-M2 execution/model object, the exact final hierarchical Student-t M6 runner with complete final prior hyperparameters, or a complete historical R package/session lock. These artifacts were not recreated by inference.

Accordingly, this repository is accurately described as an **analysis-provenance and partial computational reproducibility archive**. Version 1.0.0 may be archived and cited under that scope; it must not be described as complete raw-data-to-final-manuscript reproduction.

## Public-release cleaning

Only non-scientific workflow text, local paths, cache files, and other non-public operational traces were removed or generalized. Analytic estimands, split rules, thresholds, hashes, calculations, and aggregate numerical results were not intentionally altered.
