# Public release checklist

Before creating the first GitHub Release and linking the repository to Zenodo:

- [ ] Add only audited scripts that contributed to the reported workflow.
- [ ] Remove hard-coded local paths, credentials, tokens, and private identifiers.
- [ ] Do not upload raw NFL/PFF source data or restricted row-level derivatives.
- [ ] Add frozen configuration files and reconstruction instructions.
- [ ] Add non-restricted result and figure-source tables used by the final report.
- [ ] Add complete R `sessionInfo()` / package snapshot when available.
- [ ] Add the complete Python environment export when available.
- [ ] Generate a SHA256 manifest over the final public release contents.
- [ ] Run a clean-environment smoke test from the repository README.
- [ ] Verify that manuscript, supplement, README, and code use the same M0–M7 terminology and numerical values.
- [ ] Verify that no internal prompts, chat transcripts, debugging conversations, reviewer correspondence, or submission-only files are present.
- [ ] Tag the frozen release (recommended: `v1.0.0`).
- [ ] Only after the tag is frozen, connect GitHub to Zenodo and mint the archival DOI.
