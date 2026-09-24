# NFL EDGE Work–Recovery

Reproducibility and analysis-provenance repository for:

**Repeated pass-rush performance in NFL EDGE defenders: recent kinematic history, inter-rush elapsed time, and cross-season replication**

Authors: **Yijin Jiang, Ziyan Yan, and Lehai Lin**.

## Release status

**Version 1.0.0** is an **analysis-provenance and partial computational reproducibility archive**. It contains recovered source-reconstruction and QA scripts, frozen analysis configuration, the functional-history/FPCA builder, final non-restricted result tables, software-version records, and an explicit runbook.

It must **not** currently be described as complete raw-data-to-final-manuscript reproducibility. The canonical archive available for the public-release audit did not contain the exact final GAM-M2 execution/model object, the exact final hierarchical Bayesian M6 runner and complete prior hyperparameters, or a complete historical R package/session lock. Those items have not been reconstructed or inferred.

## Data

Raw NFL Big Data Bowl, PFF, Kaggle, nflverse, or other third-party source files are not redistributed here. Obtain source data from the original providers and comply with their terms.

Primary sources include:

- NFL Big Data Bowl 2023 (2021 season)
- NFL Big Data Bowl 2025 (2022 season)
- nflverse public datasets used for supplementary football context

## Primary outcome

`ΔV0–1s = median[s(0.8), s(0.9), s(1.0)] − median[s(0.0), s(0.1), s(0.2)]`

Tracking is sampled at 10 Hz. Strict windows use no interpolation. Absolute speed-derived quantities reported in the manuscript are converted to SI units using `1 yard = 0.9144 m`.

## Repository contents

- `code/` — recovered/vetted scripts plus public-release validation tools
- `config/` — frozen model/configuration records
- `results/` — final non-restricted main and supplementary tables plus claim registry
- `environment/` — known software/runtime versions and limitations
- `docs/` — runbook, data-access rules, and reproducibility-status statement
- `derived_data/` — placeholder for reconstruction-safe derived aggregates only

## Reproducibility boundary

The public archive can verify the frozen analysis specification, cohort/QC logic, selected preprocessing and FPCA implementation, and the numerical consistency of the released aggregate results. Exact end-to-end refitting of the final GAM and Bayesian models requires recovery of the missing canonical final runners/environment records described in `docs/REPRODUCIBILITY_STATUS.md`.

Do not substitute newly written model code and describe it as the original executed analysis.

## Software

Known frozen records identify R 4.5.3, CmdStanR 0.9.0.9002, CmdStan 2.39.0, Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, and XGBoost 3.1.3. Later parity records additionally identify pyarrow 25.0.1 and interpret 0.7.8. These known versions are not a complete historical lockfile.

## Citation

Citation metadata are provided in `CITATION.cff`. After the GitHub v1.0.0 release is archived in Zenodo, add the minted DOI to both the repository metadata and the manuscript data/code-availability statement.

## License

Original repository code may be released under the repository MIT License. Third-party data remain governed by their original licenses and terms.
