# Contributing to Interpretable Regulatory Genomics

This guide explains how to propose, develop and submit changes to this research project on ENCODE cCRE classification. Following it keeps the code reproducible and the results traceable.

## Contents

- [Getting started](#getting-started)
- [Development standards](#development-standards)
- [Experiment conventions](#experiment-conventions)
- [Repository hygiene](#repository-hygiene)
- [Git workflow and pull requests](#git-workflow-and-pull-requests)
- [Conduct and security](#conduct-and-security)

## Getting started

1. Read the [README](README.md), then the [contributor onboarding brief](docs/12-contributor-onboarding.md) and the [glossary and project memory](docs/11-glossary-project-memory.md). The full document index is in [docs/README.md](docs/README.md).
2. Check the GitHub issues to see whether your bug or proposal has already been discussed.
3. Fork the repository and clone your fork.
4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Development standards

### Python and dependencies

- Target Python 3.10 or later (CI runs 3.10).
- Declare dependencies in `requirements.txt`.
- Discuss a new dependency in the issue or pull request first. The code must stay runnable on Kaggle-level compute: no large GPU clusters and no scratch-trained genomic transformers.

### Code quality

- Lint and format with [Ruff](https://docs.astral.sh/ruff/); the configuration is in [ruff.toml](ruff.toml). The pull-request checks run both commands below on pull requests that touch `src/`, `notebook/` or `requirements.txt`:

  ```bash
  ruff check .
  ruff format --check .
  ```

- Run the tests before every pull request:

  ```bash
  python -m pytest tests/ -v
  ```

- Type annotations in `src/` are checked with `mypy src/ --ignore-missing-imports` in CI.
- Document biological assumptions and choices in comments and docstrings, for example negative-sampling ratios and chromosome-holdout choices.
- Run notebooks top to bottom without error and remove temporary test cells before committing.

### Chromosome-holdout split

Never use random train/test splits; they leak information between neighbouring and homologous sequences. Hold out whole chromosomes. The canonical split is:

| Partition | Chromosomes |
|-----------|-------------|
| Train | chr1-14, X, Y |
| Validation | chr15-18 |
| Test | chr19-22 |

Report any deviation explicitly in the write-up.

## Experiment conventions

- **Precommit the decision rule.** Write the hypotheses, the metric and the decision rule in the notebook header before the run. Report the literal outcome, including null and negative results, and disclose any deviation from the precommitted design.
- **Record every run.** Add a row to [experiments/REGISTRY.md](experiments/REGISTRY.md), keep the run record under `experiments/runs/<run_id>/` (`run.yaml`, log, `results/`), and write the analysis to `docs/results/`. See [kaggle/README.md](kaggle/README.md) for the Kaggle run protocol.
- **Trace every claim.** A statement about our own results must cite a write-up in `docs/results/` or a run record. Do not cite legacy registry content.
- **Keep secrets out of the repository.** Never commit tokens or credentials; publish from Kaggle with a Kaggle Secret.

## Repository hygiene

- Do not commit large files. Raw and processed data (`/data/`), archives, media and the large Kaggle run outputs (`experiments/runs/*/output/`) are git-ignored; publish them as Kaggle or Hugging Face datasets instead and pull only small outputs into git.
- Markdown under `docs/` is the source of truth. Do not commit generated PDFs.
- Do not commit local tooling output (`graphify-out/`, `drafts/`).

## Git workflow and pull requests

1. Branch from an up-to-date `main`. Use a prefix that names the change type: `feat/`, `fix/`, `docs/`, `refactor/` or `chore/`.
2. Write commit messages in Conventional Commit style, with an optional scope and a short imperative summary, for example `feat: add notebook 31 label-stratified cluster control` or `docs(manuscript): extend introduction`. The pull-request number is appended on squash merge.
3. Open a pull request against `main` using the [pull request template](.github/pull_request_template.md). Describe the problem, the change and how you verified it.
4. Make sure the tests and lint checks pass. A project maintainer reviews the pull request before merging; [.github/CODEOWNERS](.github/CODEOWNERS) lists the default owners.
5. Do not edit `CHANGELOG.md` by hand for your change. A workflow opens a changelog pull request after each merge.

## Conduct and security

- Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
- Report vulnerabilities privately, as described in the [Security Policy](SECURITY.md).
