# Git workflow

**GitHub Flow** for a single-developer course project: `main` always works and can be submitted;
each piece of work is done on a short-lived branch and enters `main` through a pull request.

## Branch names: `<category>/<short-description>`

| Category | For | Example |
|---|---|---|
| `feat/` | New analysis, figure, table or code capability | `feat/figures-compliance` |
| `fix/` | Fix of a bug or a deviation from the brief | `fix/report-methods-text` |
| `docs/` | README, report text, references | `docs/references-and-attributions` |
| `chore/` | Packaging, environment, repository upkeep | `chore/submission-packaging` |
| `exp/` | Experiment (the result enters `main` only after validation) | `exp/threshold-adjustment` |

## Commit messages: Conventional Commits

`<type>(<scope>): <summary>` — types `feat`, `fix`, `docs`, `chore`, `refactor`, `test`.
The summary is in the imperative mood and at most 72 characters; the reasoning goes in the body. One commit holds one logical change.

## Flow

1. `git switch main && git pull` → `git switch -c <category>/<name>`
2. Small, meaningful commits.
3. Open a pull request (template: `.github/pull_request_template.md`), link it with `Closes #<issue>`, review it yourself and merge it with a **merge commit, not squash** (so the branch history stays visible).
4. Merged branches are deleted.
5. Milestones are tagged, e.g. `v1.0-submission`.

## What stays out of the repository

Raw data, `outputs/`, model weights (`*.pt`), `.npy/.npz` caches, report binaries (`.docx/.pdf`) and zips are kept out with `.gitignore`.
Weights and the report are shared in the submission zip, or as a GitHub Release attachment if needed. Secret keys or personal access tokens are never committed.

## Work packages and branches

| Branch | Scope |
|---|---|
| `feat/figures-compliance` | Same epoch range, macro-averaged ROC/PR, detailed architecture diagram, figure captions |
| `chore/data-cache-and-setup` | Archive cached on Drive, shared setup cell |
| `feat/xai-true-class-deletion` | Deletion curve recomputed with the true class, border-band analysis |
| `feat/results-csv-hybrid-rows` | `results.csv`: hybrid rows, CPU latency columns |
| `feat/report-clinical-ablation-tables` | Clinical error definition and sensitivity/specificity, ablation and hybrid ablation tables in the brief's format, appendix tables/figures for all models, confidence-interval table |
| `docs/references-and-attributions` | Reference check, SE/CBAM/soft-label and software citations |
| `docs/literature-strengths` | "Strength" column in the literature table |
| `feat/main-notebook` | Main notebook that runs start to finish (from saved outputs) |
| `chore/submission-packaging` | README (download command, SHA256), `make_submission.py`, submission folder |
| `docs/report-brief-compliance` | Latency protocol, audit file count, flip rationale, accuracy curves for all networks |
| `chore/english-translation` | All code, notebooks, documentation and outputs in English |
