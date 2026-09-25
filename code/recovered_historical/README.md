# Recovered historical execution code

These files are byte-for-byte recovered historical artifacts from the audited stage archives unless otherwise noted in `audit/SOURCE_ARTIFACT_HASHES.csv`. They are preserved for provenance.

Important boundaries:

- Stage 2B: the main locked-holdout runner is recovered, but its imported `run_canonical_gam_support.py` helper was not recovered. Exact Stage 2B predictive refitting is therefore not executable from this repository alone.
- Stage 2E: the final Bayesian refit and split-half reliability runners are recovered. They use Python/PyMC. The exact historical PyMC version and the local `legacy_arviz` compatibility directory were not retained.
- Stage 2J: pair construction, augmentation, ecological replication, and harmonized-recovery scripts are recovered; the predictive Ridge+spline replication runner was not recovered.
- Stage 2D: the prespecification artifact is recovered, but the primary Bayesian ecological-pressure execution runner was not recovered.
- Stage 2K: result-layer material is retained elsewhere in the project history, but the pooled synthesis execution runner was not recovered.

The recovered scripts contain historical `/mnt/data` paths. Those paths are part of the historical execution record and are not evidence that the files can be run unchanged on another machine. Do not modify these files and then describe the modified versions as the original executed code.
