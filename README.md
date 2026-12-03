# Pass-rush exposure, early-rush kinematics and temporal consistency of individual associations in NFL defenders: a two-season tracking study

Version: 1.1.0

## Research scope

Retrospective secondary analysis of NFL tracking and competition records from 2021 (Weeks 1–8) and 2022 (Weeks 1–9). The primary analysis comprises 25,791 within-drive pairs. Early-rush speed change is the difference between median speeds at 0.8–1.0 and 0–0.2 s after the snap; native yards/s are converted to m/s by multiplying by 0.9144. Inter-rush elapsed time denotes snap-to-snap elapsed time, not passive recovery.

## Repository contents

- `analysis/`: recovered Python analysis implementations (cohort preparation, prediction, associations, sensitivity analyses, Bayesian models and temporal consistency). Module names and command-line path defaults are adapted for distribution; scientific computations are retained. Some original input archive identifiers are retained for compatibility and hash verification. These programs require separately obtained analysis inputs and are not a self-contained raw-to-results pipeline.
- `figures/reproduce_figures.R`: native R plotting code for the four article figures; reads the archived inputs, verifies their SHA-256 values and checks panel statistics against reference tables. It exports vector PDF, 1200-dpi TIFF, PNG, panel data and numeric verification records. It does not refit models.
- `results/figure_data/`: 14 aggregate reference tables for figures and main results.
- `results/supplementary_tables.zip`: 138 supplementary statistical CSV tables, including model estimates, convergence diagnostics and sensitivity results. Extract this archive into `results/` to recover the `results/supplementary_tables/` directory. The corresponding tables are also available in the full Zenodo archive. This packaging does not modify the statistical results or the figure reproduction code.
- `metadata/`: scientific input hashes, analysis-code provenance and the observed Python dependency versions. The recorded Python environment is not a complete cross-platform installation lock file.

## Data sources and access

- NFL Big Data Bowl 2023 (2021 tracking and scouting data): https://www.kaggle.com/competitions/nfl-big-data-bowl-2023
- NFL Big Data Bowl 2025 (2022 tracking and competition data): https://www.kaggle.com/competitions/nfl-big-data-bowl-2025
- nflverse (auxiliary game, play and workload records): https://nflverse.nflverse.com/

Access and use remain subject to the respective source terms. This distribution does not contain original tracking files, player-level predictions, individual random-slope files, or full posterior draws. The input names and SHA-256 values in `metadata/figure_input_sha256.csv` identify the archived files used for figure reconstruction; the inputs must be obtained separately under appropriate access conditions. The files cannot be reconstructed solely from aggregate tables. Full historical raw-to-intermediate reconstruction is not established by the archived analysis code alone.

## Figure reproduction

In R or RStudio, set the three paths to the repository, a directory containing the archived inputs, and a new writable output directory. The archived filenames and directory hierarchy must match `metadata/figure_input_sha256.csv`.

```r
Sys.setenv(NFL_REPOSITORY_DIR = "/path/to/repository",
           NFL_INPUT_DIR = "/path/to/analysis_inputs",
           NFL_OUTPUT_DIR = "/path/to/new_figure_output")
source(file.path(Sys.getenv("NFL_REPOSITORY_DIR"), "figures", "reproduce_figures.R"), encoding = "UTF-8")
```

Figure reproduction was verified in R 4.5.3 on Windows x64 using separately retained archived inputs. The four TIFF outputs matched the archived article figures byte for byte. Base R with Cairo graphics is required. SHA-256 uses an installed `digest` or `openssl` package, or Windows `certutil` if neither is installed. Individual scatter coordinates and event-level ECDF coordinates generated locally are not included in this distribution. See `figures/figure_legends.txt` for the definitions and uncertainty intervals.

## Analysis programs

Each Python entry point accepts `--help`. The analysis scripts require the original intermediate data archives with the identifiers specified in the code, including their original manifests. Provide a separate writable analysis directory to avoid overwriting archived results. The statistical approach and limitations are described in the article and supplementary information. The archived programs may generate participant-level outputs; these must not be publicly redistributed without appropriate permissions. The recorded versions in `metadata/observed_python_environment.csv` describe the observed Bayesian environment; other analysis dependencies (e.g. statsmodels) may be required. No end-to-end execution guarantee is made for the distributed programs.

## Ethics

The Sports Science Experiment Ethics Committee of Beijing Sport University determined that an ethics application was not required for this secondary analysis. No participants were recruited or contacted, and no new measurements or interventions were conducted.

## Reuse and citation

Cite the associated article and the underlying data sources. Third-party data remain governed by their respective terms; this repository grants no rights to redistribute those data. The MIT License in `LICENSE` applies to original repository software only; it does not license third-party datasets or other externally sourced material. See `CITATION.cff` for software citation metadata.
