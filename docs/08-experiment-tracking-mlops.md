# 08 - Experiment Tracking and MLOps

Purpose: define how experiments are recorded, versioned and published so every result can be re-derived. Section 2 describes current practice; the later sections keep the original plan with "Actual" notes where practice differs.

| Field | Value |
|-------|-------|
| Document ID | MLO-001 |
| Status | Living document (Section 2 current; Sections 3-10 original plan, partly superseded) |
| Version | 1.1 |
| Created | 2026-06-07 |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | Run records, naming, notebook rules, versioning, artifact storage and reproducibility checks |
| Related docs | [Technical Design](./03-technical-design-document.md), [Modeling Roadmap](./06-modeling-roadmap.md), [Roadmap](./10-roadmap-milestones.md) |

## Contents

1. [Philosophy](#1-philosophy)
2. [Tracking as practiced (runs 01-33)](#2-tracking-as-practiced-runs-01-33)
3. [Folder conventions](#3-folder-conventions)
4. [Experiment naming convention](#4-experiment-naming-convention)
5. [Notebook hygiene](#5-notebook-hygiene)
6. [Versioning strategy](#6-versioning-strategy)
7. [Metrics logging](#7-metrics-logging)
8. [Model artifact storage](#8-model-artifact-storage)
9. [Reproducibility checklist](#9-reproducibility-checklist)
10. [Upgrading to external tracking](#10-upgrading-to-external-tracking-optional-later)

---

## 1. Philosophy

This project uses a **lightweight, file-based MLOps approach** appropriate for a small team working on Kaggle. No complex infrastructure (MLflow servers, Kubernetes, cloud pipelines) is required. The system should be:

- **Simple**: File-based logging that any team member can read and update.
- **Reproducible**: Every result can be re-derived from logged metadata.
- **Portable**: Works identically on Kaggle, local machines, and Google Colab.
- **Evolvable**: Can be upgraded to W&B or MLflow later without losing historical data.

> **Actual:** The file-based approach was kept. No external tracker was adopted for runs 01-33. See [Section 2](#2-tracking-as-practiced-runs-01-33).

---

## 2. Tracking as practiced (runs 01-33)

This is the process the repository follows today. Sections 3-10 keep the original 2026-06-07 plan; each carries an "Actual" note where practice differs.

### 2.1 Lifecycle of a run

1. **Precommit.** Write the question, hypotheses and the decision rule in the notebook header before any run (see the header of `kaggle/kernels/15-longk-xgb/15_longk_xgb.py` for the format). State limitations in advance.
2. **Smoke test.** Push a tiny version (small subsample, 1 epoch, 1 seed) and check it. Smoke results are never used as results.
3. **Full run on Kaggle.** `kaggle kernels push -p kaggle/kernels/<slug>`; record the pinned kernel version.
4. **Pull small outputs only.** Fetch CSV/JSON outputs and the log; never the whole working folder.
5. **Record.** Create `experiments/runs/<YYYYMMDD>_<kernel-slug>/` containing `run.yaml`, the log (`<slug>.log`) and `results/` (small CSV/JSON files and `protocol.json`).
6. **Write up.** Add the analysis to `docs/results/` and an entry to [`experiments/REGISTRY.md`](../experiments/REGISTRY.md) (Section 1 of the registry is the authoritative record).
7. **Publish.** Push model weights to a Hugging Face model repository (one repository per experiment) and the run record to the run-record datasets (`PxALabs/irg-experiment-runs` on Hugging Face, `purvanshj009/irg-experiment-runs` on Kaggle). Publishing runs inside Kaggle through small push kernels (for example `kaggle/kernels/30-push-run-records-to-hf/`), so nothing large is downloaded locally. A Hugging Face token is supplied as a Kaggle Secret and is never printed or committed.
8. **Open a PR** with the notebook, run record and results document. Full protocol: [`kaggle/README.md`](../kaggle/README.md).

### 2.2 What a run folder holds

| File | Content |
|------|---------|
| `run.yaml` | `run_id`, `kernel`, pinned `kernel_version`, `notebook`, `inputs`, `seeds`, `accelerator`, `runtime_s`, link to the results document, notes (fields vary by run; GPU hours appear where measured) |
| `<slug>.log` | Execution log; together with the pinned kernel version this is the execution record, because the Kaggle CLI cannot download the executed notebook |
| `results/protocol.json` | Settings actually used (seeds, device, epochs, batch size, library versions, runtime) |
| `results/*.csv`, `*.json` | Small result tables |

Large artifacts (`experiments/runs/*/output/`) are git-ignored.

### 2.3 Rules that differ from the original plan

| Topic | Practice |
|-------|----------|
| Experiment identity | Run folder name `<YYYYMMDD>_<kernel-slug>` (for example `20261119_irg-06-cnn-baselines`), not `exp_NNN_...` |
| Index | `experiments/REGISTRY.md`, with columns Run, Notebook, Question, Headline, Write-up, Published artefacts |
| Decision rules | Precommitted in the notebook header before the run. Changes are dated amendments written before any full run (for example "AMENDMENT" blocks in the headers of notebooks 19, 23, 24 and 26); superseded text is not deleted |
| Negative and mixed results | Reported with the literal rule outcome (H0, H1 or mixed), including when the precommitted rule was flawed (run 14) |
| Metrics files | Per-run CSV/JSON in `results/`; no per-experiment `metrics.json` |
| Environment record | `protocol.json` and the log (library versions, device); the Kaggle base image is pinned in `kernel-metadata.json` |
| Notebook source | `kaggle/kernels/<slug>/` (metadata, and the `.py` and `.ipynb` sources for later kernels) |
| Large artifacts | Hugging Face model repositories; not committed |
| Reproducibility check | Re-scoring published models in a separate kernel (run 17 re-scored 21 saved models; maximum absolute AUROC difference 4.71e-08 against a 5e-4 tolerance) |
| Legacy logs | `experiments/logs/exp_001`-`exp_004`, `exp_011`, `exp_012` follow the original plan but are superseded and must not be cited (see [`experiments/logs/README.md`](../experiments/logs/README.md)) |
| External tracker | Not used; file-based tracking has been sufficient |
| `src/tracking` | `ExperimentLogger` in [`src/tracking/logger.py`](../src/tracking/logger.py) writes the legacy `config.yaml` and `metrics.json` format; the Kaggle runs do not use it |

<!-- TODO(verify): Confirm whether src/tracking/logger.py is still intended for use or should be marked legacy in code. -->

---

## 3. Folder Conventions

> **Historical plan.** The `experiments/logs|models|figures|reports` layout below was used only for the legacy experiments. Today `experiments/` holds `REGISTRY.md` and `runs/` (one folder per Kaggle run). `experiments/models/`, `experiments/figures/` and `experiments/reports/` are empty; `data/` is git-ignored; source code lives in `src/`, Kaggle kernels in `kaggle/kernels/` and `notebook/`. Feature caches named below were not adopted as a convention.

### 3.1 Top-Level Structure

```text
project-root/
├── data/
│   ├── raw/                         # Downloaded source files (never modified)
│   │   ├── encode/                  # ENCODE BED/narrowPeak files
│   │   ├── reference/               # hg38 FASTA files
│   │   ├── motifs/                  # JASPAR PFMs
│   │   └── annotations/            # GENCODE GTF
│   ├── processed/                   # Processed/cleaned data
│   │   ├── sequences/              # Extracted DNA sequences
│   │   └── labels/                 # Label files with splits
│   ├── features/                    # Cached feature matrices
│   │   ├── kmer_k4_v0.1.0.npz
│   │   ├── kmer_k5_v0.1.0.npz
│   │   ├── onehot_v0.1.0.npz
│   │   └── gc_dinuc_v0.1.0.npz
│   └── splits/                      # Split definitions
│       └── chrom_holdout_v0.1.0.json
├── src/                             # Source code modules
├── notebooks/                       # Exploration and Kaggle notebooks
├── experiments/                     # ALL experiment outputs go here
│   ├── logs/                        # Experiment metadata and metrics
│   │   ├── exp_001_logistic_kmer4/
│   │   │   ├── config.yaml
│   │   │   ├── metrics.json
│   │   │   └── notes.md
│   │   └── exp_002_rf_kmer456/
│   │       ├── config.yaml
│   │       ├── metrics.json
│   │       └── notes.md
│   ├── models/                      # Saved model artifacts
│   │   ├── exp_001_logistic_kmer4/
│   │   │   └── model.pkl
│   │   └── exp_002_rf_kmer456/
│   │       └── model.pkl
│   ├── figures/                     # Generated plots
│   │   ├── exp_001_logistic_kmer4/
│   │   │   ├── confusion_matrix.png
│   │   │   └── roc_curve.png
│   │   └── exp_002_rf_kmer456/
│   │       ├── confusion_matrix.png
│   │       ├── roc_curve.png
│   │       ├── feature_importance.png
│   │       └── shap_summary.png
│   └── reports/                     # Generated summary reports
│       └── model_comparison_v0.1.0.md
├── configs/                         # Configuration files
├── tests/                           # Unit tests
└── docs/                            # Documentation (this pack)
```

### 3.2 Rules

1. **`data/raw/` is read-only** after initial download. Never modify raw files.
2. **`data/processed/` and `data/features/`** are derived from raw data. They can be regenerated by re-running the pipeline.
3. **`experiments/`** is the single source of truth for all experiment outputs.
4. **Every experiment gets its own subdirectory** under `experiments/logs/`, `experiments/models/`, and `experiments/figures/`.
5. **No experiment outputs in `notebooks/`**. Notebooks save outputs to `experiments/`.

---

## 4. Experiment Naming Convention

> **Historical plan.** Runs are named `<YYYYMMDD>_<kernel-slug>` (Section 2.3). The `exp_NNN_...` scheme applies only to the legacy logs.

### 4.1 Format

```text
exp_{NNN}_{model}_{features}[_{variant}]
```

| Component | Description | Examples |
|-----------|-------------|---------|
| `NNN` | Three-digit sequential number | `001`, `002`, `015` |
| `model` | Model family short name | `logistic`, `rf`, `xgb`, `cnn`, `pretrained` |
| `features` | Feature set short name | `kmer4`, `kmer456`, `kmer_gc`, `onehot`, `dnabert2` |
| `variant` | Optional: distinguishes sub-experiments | `gcmatch`, `flanking`, `k562`, `gm12878` |

### 4.2 Examples

```text
exp_001_logistic_kmer4
exp_002_rf_kmer456
exp_003_xgb_kmer_gc_motif
exp_004_rf_kmer456_flanking_neg
exp_005_cnn_onehot
exp_006_cnn_onehot_k562
exp_007_cnn_onehot_gm12878
exp_008_pretrained_dnabert2_embed
exp_009_xgb_kmer_dnabert2_hybrid
```

### 4.3 Naming Registry

The example table below is illustrative (its values are not project results). The real registry is [`experiments/REGISTRY.md`](../experiments/REGISTRY.md).

Maintain a running experiment registry in `experiments/REGISTRY.md`:

```markdown
# Experiment Registry

| ID | Name | Phase | Status | Key result |
|----|------|-------|--------|------------|
| 001 | exp_001_logistic_kmer4 | 1 | Complete | AUROC = 0.72 |
| 002 | exp_002_rf_kmer456 | 1 | Complete | AUROC = 0.81 |
| 003 | exp_003_xgb_kmer_gc_motif | 1 | Running | — |
```

---

## 5. Notebook Hygiene

> **Actual:** Notebooks run on Kaggle from `kaggle/kernels/<slug>/`. The decision-rule header (hypotheses, precommitted reading, stated limitations) replaces the metadata-comment header below; dataset, split and seeds are recorded in `run.yaml` and `protocol.json`. Rules in 5.2 and 5.3 still apply, as does the CONTRIBUTING requirement that notebooks run top-to-bottom before commit.

### 5.1 Notebook Header Template

Every notebook must begin with a metadata cell:

```python
# ============================================
# Experiment: exp_002_rf_kmer456
# Date: 2026-06-15
# Author: [team member name]
# Purpose: Train random forest on k-mer (k=4,5,6) features
# Data version: cCRE_v3_2026-06-07 / hg38_GRCh38.p14
# Feature version: kmer_k456_v0.1.0
# Split version: chrom_holdout_v0.1.0
# Random seed: 42
# Environment: Kaggle GPU T4 / Python 3.10
# ============================================
```

### 5.2 Notebook Structure Rules

| Rule | Rationale |
|------|-----------|
| **1. Header cell with metadata** | Reproducibility; experiment identification |
| **2. Imports cell** | All imports at the top; explicit versions logged |
| **3. Configuration cell** | All hyperparameters defined in one place (dict or YAML) |
| **4. Data loading cell** | Load from versioned paths; print shapes and checksums |
| **5. Modeling cells** | Train, evaluate, interpret — in clearly separated sections |
| **6. Logging cell** | Save config, metrics, and artifacts to `experiments/` |
| **7. Summary cell** | Print key results; compare to previous experiments |
| **8. Clear outputs before commit** | Keep repository clean; outputs are in `experiments/` |

### 5.3 Kaggle-Specific Notebook Rules

| Rule | Detail |
|------|--------|
| **Self-contained** | Kaggle notebooks must include or import all required code |
| **Dataset references** | Use Kaggle dataset paths (`/kaggle/input/...`) |
| **Output saving** | Save to `/kaggle/working/` (auto-persisted as notebook output) |
| **Install dependencies** | `!pip install` at top if needed; comment with version |
| **GPU check** | Include a cell that checks GPU availability and prints device info |

---

## 6. Versioning Strategy

> **Actual:** The dataset is versioned as the Hugging Face repository `PxALabs/encode-regulatory-elements` (data card: [`docs/data/DATA_CARD.md`](./data/DATA_CARD.md)); runs pin Kaggle kernel versions. The canonical split is train chr1-14,X,Y / validation chr15-18 / test chr19-22 (`experiments/REGISTRY.md`). Branching follows [`CONTRIBUTING.md`](../CONTRIBUTING.md) (`feat/`, `fix/`, `docs/`, `refactor/` prefixes from `main`); no `dev` branch is used.

<!-- TODO(verify): the processed-dataset version string (v2.1) and whether release tags are used; no git tags were found. -->

### 6.1 Data Versioning

| What | Version format | Example |
|------|----------------|---------|
| ENCODE download | `{source}_{release}_{download_date}` | `cCRE_v3_2026-06-07` |
| Reference genome | `{assembly}_{patch}` | `hg38_GRCh38.p14` |
| Processed dataset | Semantic version | `processed_v0.1.0` |
| Feature cache | `{feature_type}_{config_hash}` | `kmer_k456_v0.1.0` |
| Split definition | Semantic version | `chrom_holdout_v0.1.0` |

### 6.2 Code Versioning

- **Git** for all source code and notebooks (with outputs cleared).
- **Branching strategy**: `main` (stable) + `dev` (active development) + feature branches.
- **Commit messages**: Conventional commits format (`feat:`, `fix:`, `data:`, `exp:`, `docs:`).
- **Tags**: Tag releases that correspond to major experiment milestones (e.g., `v0.1.0-baseline`).

### 6.3 Model Versioning

| Model artifact | Location | Naming |
|----------------|----------|--------|
| Trained model | `experiments/models/{exp_name}/model.pkl` | One model per experiment directory |
| Model config | `experiments/logs/{exp_name}/config.yaml` | Hyperparameters that produced the model |
| Model metrics | `experiments/logs/{exp_name}/metrics.json` | Evaluation metrics |

---

## 7. Metrics Logging

> **Historical plan.** The `metrics.json` and `config.yaml` formats below are used by the legacy logs only. Current runs store settings in `run.yaml` and `results/protocol.json`, and metrics in `results/*.csv|json`. The values in the examples are illustrative, not project results; the config example lists a chromosome split that differs from the canonical split above.

### 7.1 Metrics File Format

Each experiment saves a `metrics.json`:

```json
{
  "experiment_name": "exp_002_rf_kmer456",
  "timestamp": "2026-06-15T14:30:00Z",
  "model_family": "random_forest",
  "features": "kmer_k456",
  "dataset_version": "cCRE_v3_2026-06-07",
  "split_version": "chrom_holdout_v0.1.0",
  "random_seed": 42,
  "hyperparameters": {
    "n_estimators": 500,
    "max_depth": 20,
    "min_samples_split": 5,
    "class_weight": "balanced"
  },
  "metrics": {
    "test": {
      "auroc": 0.812,
      "auprc": 0.795,
      "accuracy": 0.763,
      "f1_macro": 0.758,
      "precision": 0.771,
      "recall": 0.745
    },
    "validation": {
      "auroc": 0.823,
      "auprc": 0.808,
      "accuracy": 0.772,
      "f1_macro": 0.768,
      "precision": 0.780,
      "recall": 0.756
    },
    "cv_5fold": {
      "auroc_mean": 0.819,
      "auroc_std": 0.012
    }
  },
  "training_time_seconds": 342,
  "peak_memory_mb": 4200,
  "environment": {
    "platform": "kaggle",
    "gpu": "T4",
    "python_version": "3.10.12",
    "sklearn_version": "1.3.2"
  }
}
```

### 7.2 Configuration File Format

Each experiment saves a `config.yaml`:

```yaml
experiment_name: "exp_002_rf_kmer456"
model:
  family: "random_forest"
  n_estimators: 500
  max_depth: 20
  min_samples_split: 5
  class_weight: "balanced"
data:
  dataset_version: "cCRE_v3_2026-06-07"
  cell_type: "K562"
  element_types: ["dELS", "PLS"]
  negative_strategy: "gc_matched_exclude_known"
  positive_negative_ratio: 1.0
features:
  type: "kmer"
  k_values: [4, 5, 6]
  include_gc: true
  include_dinucleotide: true
split:
  version: "chrom_holdout_v0.1.0"
  train_chroms: ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7",
                  "chr8", "chr9", "chr10", "chr11", "chr12", "chr13", "chr14", "chrX"]
  val_chroms: ["chr15", "chr16", "chr17", "chr18"]
  test_chroms: ["chr19", "chr20", "chr21", "chr22"]
random_seed: 42
```

---

## 8. Model Artifact Storage

> **Actual:** Weights are published to Hugging Face model repositories (one per experiment, for example `PxALabs/irg-cnn-baselines` and `PxALabs/irg-xgboost-baselines`), not stored in `experiments/models/`.

### 8.1 What to Save

| Artifact | Format | Always save? |
|----------|--------|-------------|
| Trained model | `.pkl` (scikit-learn), `.pt` (PyTorch), `.json` (XGBoost) | Yes |
| Hyperparameters | `config.yaml` | Yes |
| Evaluation metrics | `metrics.json` | Yes |
| Feature importance | `feature_importance.csv` | Yes |
| Confusion matrix plot | `confusion_matrix.png` | Yes |
| ROC curve plot | `roc_curve.png` | Yes |
| SHAP summary plot | `shap_summary.png` | If SHAP was computed |
| Saliency maps | `saliency_sample_{N}.png` | If saliency was computed |
| Training logs (loss curves) | `training_log.csv` | For neural models |
| Experiment notes | `notes.md` | Recommended |

### 8.2 What NOT to Save to Git

| Artifact | Reason | Alternative |
|----------|--------|-------------|
| Raw data files | Too large | Document download procedure; cache on Kaggle |
| Feature matrices (.npz) | Derived; can be recomputed | Document computation procedure |
| Trained model binaries (large) | Can be 100 MB+ | Store in Kaggle output or cloud storage |
| Reference genome FASTA | 3+ GB | Document download source |

### 8.3 .gitignore Template

> **Actual:** The repository `.gitignore` differs: it ignores `/data/`, `experiments/runs/*/output/`, `graphify-out/`, `drafts/`, archives and media, and does not ignore `experiments/models/`.

```gitignore
# Data
data/raw/
data/reference/
data/processed/
data/features/

# Large model artifacts
experiments/models/**/*.pkl
experiments/models/**/*.pt
experiments/models/**/*.json

# Notebook outputs
notebooks/**/.ipynb_checkpoints/

# Python
__pycache__/
*.pyc
.env

# OS
.DS_Store
Thumbs.db
```

---

## 9. Reproducibility Checklist

> **Actual:** Items 1-6 map to `run.yaml` and `protocol.json` (seeds, inputs, kernel version, library versions). Item 8 is exercised by re-scoring kernels (run 17). The verification script below targets the legacy file layout.

Before declaring any experiment "complete," verify:

| # | Check | How |
|---|-------|-----|
| 1 | Random seed is set and logged | Check `config.yaml` → `random_seed: 42` |
| 2 | Data version is logged | Check `config.yaml` → `dataset_version` |
| 3 | Split version is logged | Check `config.yaml` → `split.version` |
| 4 | All hyperparameters are logged | Compare `config.yaml` to code |
| 5 | Software versions are logged | Check `metrics.json` → `environment` |
| 6 | Metrics are saved | Check `metrics.json` exists and is non-empty |
| 7 | Feature computation is deterministic | Re-run feature extraction; verify checksums match |
| 8 | Model can be loaded and re-evaluated | Load saved model; predict on test set; verify metrics match |
| 9 | Notebook runs top-to-bottom | Clear outputs and re-run; verify success |
| 10 | No hardcoded absolute paths (except Kaggle `/kaggle/input/`) | Grep for local paths |

### 9.1 Reproducibility verification command

```python
# Quick verification script
import json
import os

def verify_experiment(exp_dir):
    """Check that an experiment is reproducible."""
    checks = []

    # Check config exists
    config_path = f"{exp_dir}/config.yaml"
    checks.append(("config exists", os.path.exists(config_path)))

    # Check metrics exist
    metrics_path = f"{exp_dir}/metrics.json"
    checks.append(("metrics exist", os.path.exists(metrics_path)))

    # Check metrics are valid JSON
    try:
        with open(metrics_path) as f:
            metrics = json.load(f)
        checks.append(("metrics valid JSON", True))
        checks.append(("has AUROC", "auroc" in metrics.get("metrics", {}).get("test", {})))
        checks.append(("has random_seed", "random_seed" in metrics))
    except (OSError, json.JSONDecodeError):
        checks.append(("metrics valid JSON", False))

    for name, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  {status} {name}")

    return all(passed for _, passed in checks)
```

---

## 10. Upgrading to External Tracking (Optional, Later)

> **Actual:** Not triggered. The run count exceeds the 20-experiment trigger below, but `experiments/REGISTRY.md` plus run folders have remained manageable.

### 10.1 When to Upgrade

| Trigger | Recommended tool |
|---------|-----------------|
| > 20 experiments and comparisons become unwieldy | Weights & Biases (free tier) |
| Multiple team members running experiments simultaneously | W&B or MLflow |
| Need interactive experiment comparison dashboards | W&B |
| Need model registry with staging/production labels | MLflow |

### 10.2 Migration Path

The file-based logging format is designed to be easily importable:

```python
# Example: migrate to W&B
import wandb
import json
import yaml

for exp_dir in sorted(glob("experiments/logs/exp_*")):
    config = yaml.safe_load(open(f"{exp_dir}/config.yaml"))
    metrics = json.load(open(f"{exp_dir}/metrics.json"))

    run = wandb.init(project="regulatory-switch", name=config["experiment_name"], config=config)
    run.log(metrics["metrics"]["test"])
    run.finish()
```

---

*End of Document 08 - Experiment Tracking and MLOps*

Next: [09 - Risk Register](./09-risk-register.md)
