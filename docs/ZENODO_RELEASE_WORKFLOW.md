# Zenodo release workflow

## Metadata source

This repository contains both `CITATION.cff` and `.zenodo.json`.

For GitHub-to-Zenodo archiving, `.zenodo.json` is the authoritative metadata source when both are present.
The v1.0.0 metadata therefore records:

- upload type: software
- version: 1.0.0
- language: English
- open access
- MIT license
- creators and ORCID identifiers
- repository scope as analysis provenance and partial computational reproducibility

## Release sequence

1. Synchronize the frozen repository tree to GitHub.
2. In Zenodo, connect the GitHub account, synchronize repositories, and enable `Hot-death/NFL-EDGE-Work-Recovery`.
3. Verify that `.zenodo.json`, `CITATION.cff`, `audit/`, `code/`, `docs/`, `results/`, and `SHA256SUMS.txt` are present on the GitHub default branch.
4. Create the GitHub release from tag `v1.0.0`.
5. Wait for Zenodo to ingest the release and create the software record/DOI.
6. Verify Zenodo creator order, title, version, license, access right, description, and files before using the DOI in the manuscript.
7. After the DOI exists, update the live repository README/CITATION metadata and manuscript Data Availability statement. The tagged v1.0.0 source archive remains the frozen release record.

## Reproducibility claim boundary

Do not describe this archive as complete raw-data-to-final-manuscript reproduction.

The release combines:

1. recovered executable historical code;
2. independently re-executed deterministic checks; and
3. frozen aggregate outputs where the exact original execution runner was not recovered.

See `docs/REPRODUCIBILITY_STATUS.md` and `audit/PROVENANCE_MAP.csv`.
