# Analysis provenance map

The machine-readable version is `audit/PROVENANCE_MAP.csv`.

- **Recovered executable historical code** means the executed-stage source file was recovered from a verified archive.
- **Clean-room re-executed** means a deterministic audit step was independently rerun after recovery.
- **Frozen-output-only** means the publication-facing aggregate is retained but the exact historical runner was not recovered.

The repository deliberately does not replace missing historical runners with newly inferred implementations.
