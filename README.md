# NFL EDGE Work–Recovery

Reproducibility repository for the study:

**Repeated pass-rush performance in NFL EDGE defenders: recent kinematic history, inter-rush elapsed time, and cross-season replication**

Authors: **Yijin Jiang, Ziyan Yan, and Lehai Lin**.

## Study overview

This retrospective observational study uses publicly released National Football League (NFL) player-tracking and play-level datasets to examine repeated pass-rush performance in defensive ends and outside linebackers. The study evaluates whether recent pass-rush kinematic history, inter-rush elapsed time, and football context provide reproducible information about subsequent early-rush speed change, and whether early-rush speed change is associated with same-rush pressure.

The analytical sequence uses 2021 data for development and locked temporal validation, followed by independent 2022 cross-season replication and secondary pooled analyses.

## Repository purpose

This repository is intended to provide the non-restricted materials needed to reproduce the published analyses as closely as permitted by the source-data licenses. The public archive is designed to contain:

- analysis and quality-assurance scripts;
- configuration files and frozen analysis specifications;
- non-restricted aggregate and figure-source tables;
- software-environment records;
- reconstruction and provenance documentation; and
- SHA256 manifests for released artifacts.

Raw NFL/PFF source files and license-restricted row-level derivatives are **not redistributed**.

## Data sources

The source competition datasets must be obtained directly from their original providers and are subject to the applicable platform and data-use terms.

- NFL Big Data Bowl 2023: https://www.kaggle.com/competitions/nfl-big-data-bowl-2023
- NFL Big Data Bowl 2025: https://www.kaggle.com/competitions/nfl-big-data-bowl-2025
- nflverse project and documentation: https://github.com/nflverse

The 2021 analysis uses the Big Data Bowl 2023 release with additional nflverse-linked football context. The independent 2022 replication uses the Big Data Bowl 2025 release.

## Primary outcome

The study-specific early-rush speed-change construct is:

`ΔV0–1s = median[s(0.8), s(0.9), s(1.0)] − median[s(0.0), s(0.1), s(0.2)]`

where tracking speed is sampled at 10 Hz. Absolute speed-derived quantities reported by the study are converted to SI units using `1 yard = 0.9144 m`.

## Reproducibility boundaries

The repository supports reproduction of the computational workflow, but it does not grant rights to redistribute the original NFL/PFF source datasets. Users must obtain the source files independently and comply with their original licenses and terms.

The analysis treats tracking-derived variables as external kinematic information. Inter-rush elapsed time is an observable temporal opportunity between efforts and is not interpreted as a direct measure of physiological recovery, fatigue, force, impulse, or metabolic load.

## Repository structure

```text
.
├── code/            # Vetted analysis and QA scripts
├── config/          # Frozen configuration/specification files
├── derived_data/    # Non-restricted aggregate or reconstruction-safe derivatives
├── results/         # Non-restricted result and figure-source tables
├── environment/     # Software versions and environment records
├── docs/            # Data-access, provenance, and reproducibility notes
├── CITATION.cff
├── LICENSE
└── README.md
```

## Software environment

Principal analyses used **R 4.5.3**. Bayesian sampling used **CmdStanR 0.9.0.9002** with **CmdStan 2.39.0**. The recorded Python environment included **Python 3.13.5**, **NumPy 2.3.5**, **pandas 2.2.3**, **scikit-learn 1.8.0**, and **XGBoost 3.1.3**.

See `environment/README.md` for the current environment record.

## Citation

Citation metadata are provided in `CITATION.cff`. A DOI will be added after the first archival release is deposited with Zenodo.

## License

Unless otherwise stated, original code in this repository is released under the MIT License. This license does **not** apply to third-party NFL, PFF, Kaggle, nflverse, or other externally sourced data, which remain governed by their respective terms.
