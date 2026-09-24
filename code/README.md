# Public analysis components

This directory contains audited scripts from the frozen analysis chain that can be released without redistributing restricted NFL/PFF source data.

Included in this batch:

- `NFL_EDGE_GATE-1F_Cohort_Covariate_Leakage_Audit_v1.0.py` — analysis-ready cohort and leakage audit.
- `NFL_EDGE_GATE-1G_Amended_Preprocessing_Validation_ReFreeze_Audit_v1.2.py` — temporal split, preprocessing, and fallback audit.
- `NFL_EDGE_STAGE-2A-0_Amended_External_Data_Augmentation_ReFreeze_Audit_v1.4.py` — authoritative external-data augmentation audit for the amended development universe.
- `NFL_EDGE_STAGE-2A_M6_FPCA_Builder_v1.0.py` — training-scope-only multivariate functional embedding builder.

The scripts were checked for hard-coded local paths and AI/chat workflow text. The scientific calculations were not altered during public-release cleaning.

These files do not constitute the complete end-to-end release yet. Additional final inferential and cross-season scripts should be added before tagging `v1.0.0` and archiving with Zenodo.
