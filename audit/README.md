# Audit records

This directory records the post-freeze provenance and unit/execution audit that preceded public release.

- `UNIT_AND_EXECUTION_CORRECTION_MAP.csv` records the deterministic yards-to-metres corrections and execution-engine corrections.
- `SOURCE_ARTIFACT_HASHES.csv` records canonical stage archive and recovered-code SHA256 values.
- `PROVENANCE_MAP.csv` identifies which analytical components are recovered executable code, deterministically re-executed checks, or frozen-output-only evidence.
- `cleanroom_reexecution/` contains non-row-level outputs from the clean-room reconstruction/design-manifest gate.
- `cleanroom_adjudication/` contains the final adjudication and archived-versus-reproduced parity-difference record.

These audit records are part of the scientific provenance. They should not be interpreted as a claim of complete end-to-end reproducibility.
