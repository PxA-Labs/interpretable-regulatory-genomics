# 12 — Contributor Onboarding Brief

| Field | Value |
|-------|-------|
| Status | Active; sections marked "Superseded" keep the original text and point to the current source |
| Version | 1.1 |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | How to set up, run, test and contribute to this repository. Document ID COB-001, created 2026-06-07. |

Purpose: tell a new contributor what the project is, what is already decided, how compute and publishing work, and how to get a change merged.

Where this brief disagrees with [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md), [kaggle/README.md](../kaggle/README.md) or [experiments/REGISTRY.md](../experiments/REGISTRY.md), those files win.

## Contents

1. [Project summary](#1-project-summary)
2. [What is already decided](#2-what-is-already-decided)
3. [What is not decided yet](#3-what-is-not-decided-yet)
4. [Coding expectations](#4-coding-expectations)
5. [Research expectations](#5-research-expectations)
6. [How to contribute without breaking scope](#6-how-to-contribute-without-breaking-scope)
7. [Getting started](#7-getting-started)
8. [Communication](#8-communication)
9. [Key documents reference](#9-key-documents-reference)
10. [Final note](#10-final-note)

Read time: about 15 minutes. Required reading after this: [Glossary and Project Memory](./11-glossary-project-memory.md), then [Project Charter](./01-project-charter.md).

---

## 1. Project Summary

### What we are building

A machine learning pipeline that:

1. Takes annotated non-coding genomic regions from ENCODE (a public database of functional genome elements).
2. Extracts DNA sequences and computes features (k-mer frequencies, motif scores, and similar).
3. Trains interpretable classifiers (logistic regression, random forests, gradient-boosted trees, shallow CNNs).
4. Predicts whether a region is likely regulatory (influencing gene expression) or non-regulatory.
5. Explains which sequence features drive each prediction (feature importance, SHAP, saliency maps).
6. Cross-references important features against known transcription factor binding motifs.

The current research question, as stated in [README.md](../README.md), is narrower: how much of a model's separation of ENCODE SCREEN v4 cCREs from non-regulatory DNA comes from sequence composition (GC, CpG, repeat content) rather than regulatory sequence grammar, and what the models learn beyond composition. Notebooks 01-29 are complete; results are indexed in [experiments/REGISTRY.md](../experiments/REGISTRY.md).

### Why it matters

- About 98% of the human genome does not code for proteins, but it contains regulatory elements that control gene expression.
- Many disease-associated genetic variants are in non-coding regions.
- Interpretable tools are needed to understand which non-coding sequences have regulatory function and why.
- Large genomic AI models exist but need large compute and often lack interpretability. This project is the interpretable, accessible alternative.

### What it is not

- Not a genomic foundation model (no billion-parameter transformer training).
- Not a medical diagnostic (no clinical claims).
- Not a wet-lab project (computational only).
- Not a generic AI dashboard (specific scientific task).
- Not a CRISPR editing platform.

---

## 2. What Is Already Decided

These decisions are locked. Do not propose changing them without reading the rationale in [Glossary — Locked Decisions](./11-glossary-project-memory.md).

| Decision | Summary |
|----------|---------|
| Scope | Interpretable ML for non-coding regulatory DNA. Not a general genome model. |
| "Regulatory switch" | A working project label for candidate regulatory patterns. Not a claim of molecular proof. |
| Compute | Kaggle notebooks. No multi-GPU clusters. |
| No transformer training from scratch | Out of scope due to compute limits. |
| Starting data | ENCODE cCREs (candidate regulatory elements), K562 cell type primary. |
| Data split | Chromosome-holdout. Train: chr1–14,X. Val: chr15–18. Test: chr19–22. |
| Modeling approach | Staged: classical ML, then CNN, then pretrained embeddings (later). |
| Interpretability | First-class requirement. Every model must produce explainable outputs. |
| Region length | 1 kb fixed-length regions for initial experiments. |

> **Update (2026-12-09).** Two rows above have moved on in practice; the original wording is kept for traceability.
>
> - Starting data: the v2.1 tables cover three biosamples (naive CD8+ T cell, K562, GM12878) with GC-matched negatives as the primary set. The legacy tables named `k562_*` were T-cell elements. See the [data card](./data/DATA_CARD.md) and [README.md](../README.md).
> - Data split: the executed split is train chr1-14, X, Y; validation chr15-18; test chr19-22 ([README.md](../README.md), [experiments/REGISTRY.md](../experiments/REGISTRY.md)). [CONTRIBUTING.md](../CONTRIBUTING.md) lists the canonical split as chr1-14 + chrX for training. <!-- TODO(verify): confirm with maintainers whether chrY is officially part of the locked training set, and update the glossary (D-numbered decision) if so. -->
>
> Language-model (foundation-model) work is on hold by decision ([README.md](../README.md)).

---

## 3. What Is NOT Decided Yet

You can contribute to these open questions. The status column records what the repository shows as of 2026-12-09.

| Question | Context | Status in repository |
|----------|---------|----------------------|
| Exact ENCODE experiment accession IDs for K562 | Multiple options were available | Resolved in practice: files `ENCFF726XBE` (T cell), `ENCFF464BRU` (K562), `ENCFF590IMH` (GM12878); see the [data card](./data/DATA_CARD.md) |
| Optimal k-mer range | Was to be determined by experiment E3 | Studied in runs 03 and 15 (see the [registry](../experiments/REGISTRY.md)) |
| Whether to include motif scan features in Phase 1 | Trade-off between simplicity and feature richness | Open in this brief; <!-- TODO(verify): check glossary open decisions for the current state --> |
| Which pretrained model for Phase 3 | DNABERT-2, Nucleotide Transformer, or HyenaDNA | Open; language-model work is on hold |
| Publication venue | Workshop, journal, or preprint | Open; manuscript draft in [docs/manuscript/](./manuscript/README.md) |
| Whether to build a demo app | Nice to have, but not core | Open |
| Code license | MIT, Apache 2.0, or BSD-3 | Resolved: MIT ([LICENSE](../LICENSE)) |

---

## 4. Coding Expectations

### 4.1 Language and Stack

Dependencies are pinned as minimum versions in [requirements.txt](../requirements.txt); CI runs Python 3.10 ([tests workflow](../.github/workflows/tests.yml)).

| Tool | Version (from `requirements.txt`) | Notes |
|------|-----------------------------------|-------|
| Python | 3.10 or newer | Primary language; 3.10 is the version used in CI and the [Dockerfile](../Dockerfile) |
| NumPy, pandas, SciPy | numpy >= 1.23.0, pandas >= 1.5.0, scipy >= 1.9.0 | Core data stack |
| scikit-learn, XGBoost | scikit-learn >= 1.2.0, xgboost >= 1.7.0 | Classical models |
| PyTorch, transformers, accelerate | torch >= 2.14.0, transformers >= 5.16.1, accelerate >= 1.14.0 | CNN models and embeddings |
| SHAP, Captum, logomaker | shap >= 0.41.0, captum >= 0.9.0, logomaker >= 0.8.7 | Attribution and motif logos |
| matplotlib, seaborn, jupyter | matplotlib >= 3.6.0, seaborn >= 0.13.2, jupyter >= 1.1.1 | Plotting and notebooks |

The original brief also listed LightGBM, pysam/pyfaidx and pybedtools. They are not in `requirements.txt`. <!-- TODO(verify): confirm whether any of LightGBM, pysam, pyfaidx or pybedtools is still planned; remove if not. -->

### 4.2 Code Structure

```text
src/
├── data/           # Data loading, parsing, sequence extraction, negative sampling
├── features/       # Feature engineering (k-mer, one-hot, GC, dinucleotide, motifs, embeddings)
├── models/         # Model definitions and registry
├── interpret/      # Interpretability methods (SHAP, CNN attribution)
└── tracking/       # Experiment logging
configs/            # default_config.yaml
scripts/            # Legacy phase-1 analysis scripts
tools/              # Developer utilities (HF export, notebook build, analysis helpers)
tests/              # pytest tests
kaggle/             # Kaggle notebook sources and metadata (the experiments)
experiments/        # Registry, run records, small result files
docs/               # Specifications, results write-ups, manuscript draft
notebook/           # Legacy phase notebooks, kept for history only
```

Superseded: the original brief also listed `src/reports/` and `src/utils/`; neither exists in the repository today.

Rules:

- Put reusable code in `src/`.
- Each experiment is a Kaggle notebook under `kaggle/kernels/NN-name/`, with a `.py` source, the built `.ipynb` and `kernel-metadata.json`. Build a notebook from its source with `python tools/notebook_utils/py2nb.py SRC.py OUT.ipynb`.
- Clean notebooks of temporary test cells and run them top to bottom without error before commit ([CONTRIBUTING.md](../CONTRIBUTING.md)).
- Document public functions and modules, including biological assumptions (negative sampling ratios, chromosome-holdout choices).

### 4.3 Code Style

CI enforces `ruff check .` and `ruff format --check .` on pull requests that touch `src/`, `notebook/` or `requirements.txt` ([pr-checks workflow](../.github/workflows/pr-checks.yml)). Ruff settings are in [ruff.toml](../ruff.toml); it ignores E402, F401 and F841.

| Rule | Detail |
|------|--------|
| Formatter and linter | `ruff format` and `ruff check` (CI). Superseded: the original brief named `black` and `flake8`. |
| Style guide | PEP 8 ([CONTRIBUTING.md](../CONTRIBUTING.md)) |
| Type hints | Use for function signatures |
| Docstrings | Google style |
| Naming | `snake_case` for functions and variables; `PascalCase` for classes |
| Imports | Grouped: standard library, third-party, local |

### 4.4 Git Workflow and Pull Requests

The repository has no long-lived `dev` branch. Work on a topic branch and open a pull request into `main`.

| Branch prefix | Purpose |
|---------------|---------|
| `feat/` | New features, notebooks or modeling approaches |
| `fix/` | Bug fixes |
| `docs/` | Documentation updates |
| `refactor/` | Code cleanup |

Other prefixes (`chore/`, `ci/`) appear in the history. Superseded: the original brief described `dev`, `feature/<name>` and `exp/<name>` branches.

Commit messages follow conventional commits, as in the history:

```text
feat: kernel to publish run records of notebooks 31-33 to Hugging Face
docs: registry rows for runs 31-33 note HF run-record publication
fix: correct off-by-one in chromosome split
```

PR flow:

1. Fork the repository and clone it, or branch from an up-to-date `main`.
2. Make the change on a topic branch; keep it focused.
3. Run the local checks in [section 7.1](#71-environment-setup).
4. Open a PR into `main`. Fill in the [PR template](../.github/pull_request_template.md): description, related issue or spec document, type of change, how you verified it, and the checklist (including that the canonical chromosome-holdout split is preserved and notebooks were run sequentially).
5. CI runs tests, lint and an import-integrity check. A maintainer reviews ([CODEOWNERS](../.github/CODEOWNERS)) and merges.
6. After a merge, a workflow opens a follow-up `changelog/update-pr-N` PR that updates [CHANGELOG.md](../CHANGELOG.md). Do not edit the changelog by hand for your PR.

Do not push directly to `main`. <!-- TODO(verify): branch-protection settings are not visible from the repository; confirm that direct pushes to main are blocked. -->

### 4.5 No Large Files in Git

Data and heavy outputs do not belong in git.

- `/data/`, `*.zip`, video files and `experiments/runs/*/output/` are git-ignored ([.gitignore](../.gitignore)).
- Large artefacts (tables, weights, predictions) are published as Kaggle or Hugging Face datasets and models, not committed. Commit only small run records, logs and result files.
- Never commit credentials: no Kaggle tokens, no Hugging Face tokens. Tokens are supplied through Kaggle Secrets (see [section 7.2](#72-kaggle-first-compute-and-publishing)).

---

## 5. Research Expectations

### 5.1 Scientific Integrity

| Rule | Why |
|------|-----|
| Never claim causality | We find statistical associations, not causal mechanisms |
| Report negative results | If a model does not work, document why; it is valuable |
| Acknowledge limitations | Every analysis should mention what it cannot tell us |
| Cite data sources | Always cite ENCODE, JASPAR and reference genome sources |
| Frame language carefully | Say "candidate regulatory pattern", not "discovered switch" |

### 5.2 Experiment Discipline

| Rule | Detail |
|------|--------|
| Precommit decision rules | Before a run, write the hypotheses, the primary metric and the decision rule in the notebook header (see the "PRECOMMITTED READING" block in [kaggle/kernels/23-tuning-budget/](../kaggle/kernels/23-tuning-budget/23_tuning_budget.py)). Report the literal outcome against that rule, including when the rule turns out to be flawed (as for run 14 in the [registry](../experiments/REGISTRY.md)). |
| Select on validation only | Hyperparameters, early stopping and model choice use the validation chromosomes. Score the test chromosomes once, after selection. |
| Name runs | Run IDs look like `20261203_irg-23-tuning-budget` (date, `irg-NN`, name). Superseded: the original brief used `exp_NNN_model_features`; those legacy IDs are not cited ([registry](../experiments/REGISTRY.md), section 2). |
| Log everything | Each run has `experiments/runs/<run_id>/` with `run.yaml` (kernel, pinned `kernel_version`, inputs, seed, runtime), the log and `results/` |
| Use the checklist | Before declaring an experiment complete, run through the reproducibility checklist in [08 — MLOps Lite](./08-experiment-tracking-mlops.md) |
| Do not skip trivial baselines | Compare to composition-only baselines (GC, CpG) and to a tuned XGBoost on 6-mers |
| Write up and register | Write the analysis in `docs/results/` and add a row to [experiments/REGISTRY.md](../experiments/REGISTRY.md) |

### 5.3 If You Want to Try Something New

```text
1. Check the Glossary: is it within scope?
2. Check the Modeling Roadmap: is it in the current phase?
3. If yes to both: proceed. Log the experiment.
4. If it is outside the current phase: propose it at the team meeting. Document it in "Open Decisions".
5. If it violates a Locked Decision: do not do it without team consensus and documented justification.
```

---

## 6. How to Contribute Without Breaking Scope

### 6.1 Safe Contributions (Always Welcome)

| Contribution type | Examples |
|-------------------|----------|
| Bug fixes | Fix data pipeline errors, correct metric calculations |
| Documentation | Improve docstrings, add README sections, update glossary |
| Experiment execution | Run planned experiments from the Modeling Roadmap |
| Visualization | Create better plots, improve report formatting |
| Code quality | Add tests, improve modularity, refactor for clarity |
| Literature | Add papers to the annotated bibliography |
| Feature engineering | New features within the defined feature framework (k-mers, motifs, GC-based) |

### 6.2 Contributions That Need Discussion

| Contribution type | Why it needs discussion |
|-------------------|-------------------------|
| New model family | Must fit within current phase and compute constraints |
| New data source | Must be evaluated for licensing, size and relevance |
| Architecture changes | Affects all downstream experiments |
| Scope expansion | May violate scope lock |
| Infrastructure changes | Moving off Kaggle, adding databases, and similar |
| New dependency | [CONTRIBUTING.md](../CONTRIBUTING.md) requires approval and Kaggle-level compute |

### 6.3 Contributions That Are Out of Scope

| Contribution type | Why it is out of scope |
|-------------------|------------------------|
| Training a genomic foundation model | Compute limits (Decision D-04) |
| Adding clinical or diagnostic features | Not a medical product (Decision D-12) |
| Wet-lab validation workflows | No lab access |
| Sequences > 10 kb (initially) | Compute limits |
| Multi-GPU training code | No multi-GPU access |

---

## 7. Getting Started

### Week 1: Orientation

- [ ] Read this document.
- [ ] Read [Glossary and Project Memory](./11-glossary-project-memory.md): all terms and locked decisions.
- [ ] Read [Project Charter](./01-project-charter.md): problem, vision, goals, non-goals.
- [ ] Read [README.md](../README.md) and skim [experiments/REGISTRY.md](../experiments/REGISTRY.md).
- [ ] Skim [Technical Design](./03-technical-design-document.md): pipeline structure.
- [ ] Set up the development environment ([section 7.1](#71-environment-setup)).
- [ ] Read one results write-up in [docs/results/](./results/) and the notebook header of the matching run.
- [ ] Review 2-3 papers from the [annotated bibliography](./annotated_bibliography.md).

### Week 2: First Contribution

- [ ] Read [Research Design](./04-research-design-document.md): experiments.
- [ ] Read [MLOps Lite](./08-experiment-tracking-mlops.md): logging conventions.
- [ ] Pick a task from the GitHub Issues list.
- [ ] Create a topic branch, implement, test, and open a PR.
- [ ] Pair with an existing team member on an experiment run.

### 7.1 Environment Setup

```bash
# Clone the repository
git clone https://github.com/PxA-Labs/interpretable-regulatory-genomics.git
cd interpretable-regulatory-genomics

# Create a virtual environment (Python 3.10 or newer)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Verify installation (the same import check CI runs)
python -c "import src; print('Main src package import successful.')"

# Run tests
pip install pytest
pytest tests/ -v

# Lint and format check (as in CI)
pip install ruff
ruff check .
ruff format --check .
```

<!-- TODO(verify): the commands above are taken from the CI workflows and requirements.txt; they were not executed when this brief was revised (pytest and ruff were not installed in the review environment). -->

Heavy experiments are not run locally. A local setup is for editing `src/`, running the tests and building notebooks.

### 7.2 Kaggle-First Compute and Publishing

Compute runs on Kaggle (free T4 or CPU); nothing in the project needs more than free-tier compute. The full protocol is in [kaggle/README.md](../kaggle/README.md). In outline:

1. Create a Kaggle account and an API token; authenticate locally with `kaggle auth login`. Never commit credentials.
2. Smoke-test first: push a tiny version (small subsample, 1 epoch, 1 seed), check it, then push the full version.
3. Push a notebook with `kaggle kernels push -p kaggle/kernels/<slug>` and note the kernel version number in `run.yaml`.
4. Pull only small outputs and the log, not the whole working folder: `kaggle kernels output <user>/<slug> -p <dir> --file-pattern '\.(csv|json)$'`.
5. Create `experiments/runs/<run_id>/` with `run.yaml`, the log and `results/`; write the analysis in `docs/results/`; add a registry row.
6. Publish large outputs from Kaggle to Hugging Face. Notebooks named `NNb-push-...` (for example `kaggle/kernels/16-push-datasets-to-hf/`) upload a run's artefacts to the [PxALabs](https://huggingface.co/PxALabs) organisation from inside Kaggle, using a Kaggle Secret named `HF_TOKEN` (write access) attached to the notebook. The token is never printed or stored in the repository.
7. Add the run to the run-record datasets (`PxALabs/irg-experiment-runs` on Hugging Face and the matching Kaggle dataset), regenerating `MANIFEST.sha256`. New datasets stay private until a maintainer reviews them and chooses the licence.
8. Open a PR with the notebook, run record and results doc, referencing the issue.

The Kaggle CLI cannot download the executed notebook; the log plus the pinned `kernel_version` is the execution record.

Kaggle dataset and notebook access for the team's private inputs is arranged through the maintainers. <!-- TODO(verify): confirm how new contributors obtain access to the private Kaggle inputs (for example encode-regulatory-switches-data and irg-source-code). -->

---

## 8. Communication

| Channel | Purpose |
|---------|---------|
| Repository Issues | Bug reports, feature requests, experiment proposals |
| Repository PRs | Code review, experiment results |
| Repository Discussions | Historical phase discussions (see [README.md](../README.md); treat as historical context) |
| Team meetings (weekly) | Sync on progress, discuss decisions, plan next steps |
| Shared doc / wiki | Meeting notes, literature reviews, design discussions |

Security issues follow [SECURITY.md](../SECURITY.md); conduct follows [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md).

---

## 9. Key Documents Reference

| Document | When to read it |
|----------|-----------------|
| [01 — Charter](./01-project-charter.md) | First. Understand what we are building and why. |
| [02 — PRD](./02-product-requirements-document.md) | When implementing features. |
| [03 — Technical Design](./03-technical-design-document.md) | When writing code. |
| [04 — Research Design](./04-research-design-document.md) | When designing experiments. |
| [05 — Dataset Strategy](./05-dataset-strategy.md) | When working with data. |
| [06 — Modeling Roadmap](./06-modeling-roadmap.md) | When choosing or proposing models. |
| [07 — Compute Memo](./07-compute-feasibility-memo.md) | When something runs out of memory. |
| [08 — MLOps Lite](./08-experiment-tracking-mlops.md) | When logging experiments. |
| [09 — Risk Register](./09-risk-register.md) | When something goes wrong. |
| [10 — Roadmap](./10-roadmap-milestones.md) | When planning work. |
| [11 — Glossary](./11-glossary-project-memory.md) | When you meet an unfamiliar term or want to propose a change. |
| [Data card](./data/DATA_CARD.md) | When working with the ENCODE tables. |
| [Registry](../experiments/REGISTRY.md) | Authoritative list of runs and results. |
| [Kaggle protocol](../kaggle/README.md) | When running or publishing a notebook. |

Some numbered documents pre-date the v2.1 tables; where they disagree with the registry, the registry wins ([README.md](../README.md)).

---

## 10. Final Note

This project is a long-term research effort, not a weekend hackathon. We value:

- Correctness over speed
- Interpretability over raw accuracy
- Reproducibility over novelty
- Documentation over cleverness
- Honest results over impressive results

Return to the [document index](./README.md).
