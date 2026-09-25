# NFL EDGE Work–Recovery

Analysis-provenance and partial computational reproducibility repository for:

**Repeated pass-rush performance in NFL EDGE defenders: recent kinematic history, inter-rush elapsed time, and cross-season replication**

Authors: **Yijin Jiang, Ziyan Yan, and Lehai Lin**.

## Release scope

This repository preserves three explicitly separated evidence classes:

1. **Recovered executable historical code** for major cohort, preprocessing, holdout-reconstruction, Bayesian and cross-season components.
2. **Independently re-executed deterministic checks** from the 2026-09-25 clean-room audit.
3. **Frozen publication-facing aggregate outputs** for components whose exact historical execution runner was not recovered.

It is therefore an **analysis-provenance and partial computational reproducibility archive**, not a claim of complete raw-data-to-final-manuscript reproduction. See `docs/REPRODUCIBILITY_STATUS.md` and `audit/PROVENANCE_MAP.csv`.

## Important pre-release correction

A provenance audit identified several speed-derived contrasts that remained on the native NFL tracking scale (yards/s) despite being labelled as m/s. Publication-facing values were deterministically converted with `1 yard = 0.9144 m`. The same audit recovered the canonical final Stage 2E Bayesian runner and established that it uses **Python/PyMC**, not CmdStanR/CmdStan. Details are in `docs/UNIT_AND_EXECUTION_AMENDMENT.md`.

## Primary outcome

`ΔV0–1s = median[s(0.8), s(0.9), s(1.0)] − median[s(0.0), s(0.1), s(0.2)]`

Tracking is sampled at 10 Hz. Strict windows use no interpolation. Absolute speed-derived publication values are reported in SI units.

## Repository contents

- `code/` — public audit code, recovered historical execution code, and Figure 3 source.
- `config/` — frozen configuration records.
- `results/` — corrected publication-facing main/supplementary tables and claim registry.
- `audit/` — canonical hashes, correction map, provenance map and clean-room audit outputs.
- `docs/` — reproducibility boundary, data access, software provenance and runbook.
- `environment/` — verification requirements and historical-software limitations.
- `derived_data/` — redistribution boundary documentation only; restricted row-level derivatives are excluded.

## Data

Raw NFL Big Data Bowl, PFF, Kaggle, nflverse and related third-party data are not redistributed. Obtain source data from the original providers and comply with their terms.

## Validation

Run:

```bash
python code/validate_release.py
```

This checks the corrected publication-facing aggregate values and claim registry. It does not claim to refit every historical model.

## Citation and Zenodo

`CITATION.cff` and `.zenodo.json` are prepared for the public release. For Zenodo's GitHub integration, `.zenodo.json` is the authoritative metadata source when both files are present. The release date and Zenodo DOI should be added only after the GitHub release is formally created and archived.

## License

Original repository code is provided under the MIT License. Third-party datasets remain governed by their original licenses and terms.
