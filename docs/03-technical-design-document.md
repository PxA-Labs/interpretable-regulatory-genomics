# Technical Design Document

Define the architecture, pipelines, storage layout and execution pattern planned for the Interpretable Regulatory Genomics project (ENCODE cCRE classification).

| Field | Value |
|-------|-------|
| Document ID | TDD-001 |
| Status | Living document (planning-stage design; implementation drift is flagged in "Implementation status" notes) |
| Version | 1.0 |
| Created | 2026-06-07 |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | Planned architecture, data pipeline, training, validation, storage and Kaggle execution pattern |
| Related docs | [PRD](./02-product-requirements-document.md), [Dataset Strategy](./05-dataset-strategy.md), [MLOps](./08-experiment-tracking-mlops.md) |

> **Implementation status (2026-12-09).** This document records the design written at project start. Runs 01-33 are complete and published; the authoritative record of what was actually run is [experiments/REGISTRY.md](../experiments/REGISTRY.md), with write-ups in [docs/results/](./results/). The executed pipeline lives mainly in Kaggle kernels ([kaggle/kernels/](../kaggle/kernels/)), tools ([tools/](../tools/)) and run folders ([experiments/runs/](../experiments/runs/)), not in the full module tree below. Differences are noted per section. Language-model and foundation-model work (Stage 3 items) is deliberately held back and has not started.

## Table of contents

1. [System Architecture](#1-system-architecture)
2. [Data Pipeline](#2-data-pipeline)
3. [Training Workflow](#3-training-workflow)
4. [Validation Workflow](#4-validation-workflow)
5. [Inference Workflow](#5-inference-workflow)
6. [Interpretability Workflow](#6-interpretability-workflow)
7. [Storage and Artifact Strategy](#7-storage-and-artifact-strategy)
8. [Notebook vs. Modular Code Structure](#8-notebook-vs-modular-code-structure)
9. [Recommended Stack](#9-recommended-stack)
10. [Kaggle-Oriented Execution Pattern](#10-kaggle-oriented-execution-pattern)
11. [Configuration Management](#11-configuration-management)
12. [Security and Access Considerations](#12-security-and-access-considerations)
13. [Future Architecture Extensions (Later Phases Only)](#13-future-architecture-extensions-later-phases-only)

---

## 1. System Architecture

### 1.1 High-Level Architecture

![High-Level Architecture](images/high_level_architecture.png)

### 1.2 Layer Responsibilities

| Layer | Responsibility | Key modules |
|-------|---------------|-------------|
| **Data Layer** | Download, parse, cache ENCODE annotations; extract sequences from reference genome; generate negative sets | `data/download.py`, `data/parse_encode.py`, `data/sequence_extractor.py`, `data/negative_sampling.py` |
| **Feature Layer** | Transform raw sequences into model-ready features (k-mers, one-hot, motif scores, GC content) | `features/kmer.py`, `features/onehot.py`, `features/motif_scanner.py`, `features/gc_content.py` |
| **Model Layer** | Train, evaluate, and store classifiers across multiple model families | `models/logistic.py`, `models/tree_ensemble.py`, `models/cnn.py`, `models/registry.py` |
| **Interpretability Layer** | Extract and visualize feature importance, SHAP values, saliency maps, motif enrichment | `interpret/importance.py`, `interpret/shap_analysis.py`, `interpret/saliency.py`, `interpret/motif_enrichment.py` |
| **Reporting Layer** | Generate evaluation reports, comparison tables, publication-ready figures | `reports/metrics_report.py`, `reports/motif_report.py`, `reports/comparison.py` |
| **Experiment Tracking Layer** | Log hyperparameters, metrics, data versions; manage model artifacts | `tracking/logger.py`, `tracking/artifact_store.py` |

> **Implementation status.** `src/` currently contains `data/` (`dataset.py`, `download.py`, `negative_sampling.py`, `parse_encode.py`, `sequence_extractor.py`), `features/` (`dinucleotide.py`, `embeddings.py`, `gc_content.py`, `kmer.py`, `motifs.py`, `onehot.py`), `models/` (`base_model.py`, `cnn.py`, `logistic.py`, `registry.py`, `train_nn.py`, `tree_ensemble.py`), `interpret/` (`cnn_interpretability.py`, `shap_analysis.py`) and `tracking/logger.py`. There is no `reports/` package, `utils/` package, `interpret/importance.py`, `interpret/saliency.py`, `interpret/motif_enrichment.py` or `tracking/artifact_store.py`; reporting and most analysis for runs 01-33 live in the Kaggle kernels and in `tools/analysis/`.

---

## 2. Data Pipeline

### 2.1 Pipeline Flow

![Data Pipeline Flow](images/data_pipeline.png)

### 2.2 Negative Region Sampling Strategy

Negative regions require careful design to avoid trivially separable datasets.

**Strategy options (implemented as configurable parameter):**

| Strategy | Description | Pros | Cons |
|----------|-------------|------|------|
| **Random genomic** | Sample random non-overlapping regions from the same chromosomes, matched by length | Simple, fast | May sample other regulatory regions (false negatives) |
| **GC-matched** | Match GC content distribution of positive regions | Controls for compositional bias | More complex sampling |
| **Flanking** | Sample from flanking regions around positives (±2–10 kb offset) | Controls for chromosomal context | May capture nearby regulatory activity |
| **Exclude-known** | Random sampling but exclude all known ENCODE-annotated regions | Reduces false negatives | Requires comprehensive annotation set |

**Default**: GC-matched + exclude-known, with a 1:1 positive-to-negative ratio (configurable up to 1:5).

### 2.3 Train / Validation / Test Split

**Chromosome-holdout scheme** to prevent spatial leakage:

| Split | Chromosomes | Rationale |
|-------|-------------|-----------|
| Train | chr1–chr14, chrX | ~70% of genome |
| Validation | chr15–chr18 | ~15% of genome |
| Test | chr19–chr22 | ~15% of genome; chr19 is gene-dense (harder test) |

This ensures no region in the test set shares a chromosome with any training region, eliminating leakage from nearby regulatory elements.

> **Implementation status.** The split actually used in runs 01-33 is train chr1-14, X, Y; validation chr15-18; test chr19-22 (see [README.md](../README.md) and [experiments/REGISTRY.md](../experiments/REGISTRY.md)). It differs from the table above only by including chrY in training. A chromosome split does not by itself rule out homology leakage; see [results/clustered_resplit.md](./results/clustered_resplit.md) and [results/cluster_control_w33.md](./results/cluster_control_w33.md). The negative strategies actually built are three per biosample, with `gc_matched` as the primary set ([data/DATA_CARD.md](./data/DATA_CARD.md)).

---

## 3. Training Workflow

![Training Workflow](images/training_workflow.png)

### 3.1 Model Registry Pattern

```python
# models/registry.py — conceptual interface
class ModelRegistry:
    """Central registry for all model families."""

    @staticmethod
    def get_model(name: str, params: dict) -> BaseModel:
        """Return an instantiated model by name."""
        registry = {
            "logistic_regression": LogisticRegulatoryModel,
            "random_forest": RandomForestRegulatoryModel,
            "xgboost": XGBoostRegulatoryModel,
            "cnn": CNNRegulatoryModel,
        }
        return registry[name](**params)

class BaseModel(ABC):
    """Abstract base for all regulatory classifiers."""
    def fit(self, X_train, y_train): ...
    def predict(self, X): ...
    def predict_proba(self, X): ...
    def get_feature_importance(self) -> pd.DataFrame: ...
    def save(self, path: str): ...
    def load(cls, path: str): ...
```

> **Implementation status.** `src/models/registry.py` implements this pattern and additionally registers `shallow_cnn`, `deep_cnn` and `attention_cnn` (PyTorch wrapper in `src/models/train_nn.py`). `BaseModel` declares `fit`, `predict`, `predict_proba` and `get_feature_importance` as abstract and implements `save` and `load` with pickle.

---

## 4. Validation Workflow

| Step | Action | Output |
|------|--------|--------|
| 1 | Load test-set features (chromosome-holdout) | Feature matrix |
| 2 | Load trained model artifact | Model object |
| 3 | Run `predict_proba` on test set | Probability vector |
| 4 | Compute AUROC, AUPRC, F1, accuracy, precision, recall | Metrics dict |
| 5 | Generate confusion matrix | Plot |
| 6 | Run cross-validation on training chromosomes (sanity check) | CV metrics |
| 7 | Compare metrics across model families | Comparison table |
| 8 | Log all results to experiment tracker | JSON / CSV log |

### 4.1 Stratification

- Within-split class balance is maintained via stratified sampling when doing cross-validation on training data.
- Chromosome-holdout split does not guarantee balanced classes per split; class weights or oversampling used if imbalance exceeds 1:3.

---

## 5. Inference Workflow

For batch inference on new/unseen genomic regions:

![Inference Workflow](images/inference_workflow.png)

**Output format**: CSV/Parquet with columns: `chrom`, `start`, `end`, `prediction`, `probability`, `model_name`, `model_version`.

---

## 6. Interpretability Workflow

![Interpretability Workflow](images/interpretability_workflow.png)

### 6.1 Interpretability Output Artifacts

| Artifact | Format | Model families |
|----------|--------|----------------|
| Feature importance table | CSV | All |
| Feature importance bar chart | PNG/SVG | All |
| SHAP summary plot | PNG/SVG | Tree-based, Linear |
| SHAP waterfall (per-sample) | PNG/SVG | Tree-based, Linear |
| Saliency heatmap | PNG/SVG | CNN |
| Integrated gradients map | PNG/SVG | CNN |
| Motif enrichment table | CSV | All (post-processing) |
| Motif logo plots | PNG/SVG | All (post-processing) |

---

## 7. Storage and Artifact Strategy

### 7.1 Directory Structure

> **Implementation status.** The tree below is the original plan. The repository today has `src/`, `tests/` (two test files: `test_phase1_updates.py`, `test_phase2_multiclass.py`), `notebook/` (singular; five legacy notebooks), `kaggle/` (kernels and datasets), `tools/`, `scripts/`, `configs/`, `docs/` and `experiments/` (`REGISTRY.md`, `runs/<run_id>/`, plus legacy `logs/`, `models/`, `figures/`, `reports/`). `data/` is git-ignored and local only; see [data/DATA_CARD.md](./data/DATA_CARD.md). There is no `setup.py` or `pyproject.toml`.

```text
project-root/
├── data/
│   ├── raw/                    # Downloaded ENCODE files (BED, narrowPeak)
│   ├── reference/              # Reference genome FASTA (or symlinks)
│   ├── processed/              # Extracted sequences, labeled datasets
│   ├── features/               # Cached feature matrices (.npz, .parquet)
│   └── splits/                 # Train/val/test split definitions (BED files)
├── src/
│   ├── data/                   # Data pipeline modules
│   ├── features/               # Feature engineering modules
│   ├── models/                 # Model definitions and registry
│   ├── interpret/              # Interpretability modules
│   ├── reports/                # Report generation
│   ├── tracking/               # Experiment logging
│   └── utils/                  # Shared utilities
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_training.ipynb
│   ├── 04_interpretability.ipynb
│   ├── 05_model_comparison.ipynb
│   └── kaggle/                 # Kaggle-specific self-contained notebooks
│       ├── kaggle_baseline.ipynb
│       └── kaggle_full_pipeline.ipynb
├── experiments/
│   ├── logs/                   # Experiment logs (JSON/CSV)
│   ├── models/                 # Saved model artifacts
│   ├── figures/                # Generated plots and figures
│   └── reports/                # Generated reports
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_interpret.py
├── docs/                       # This documentation pack
├── configs/
│   ├── default_config.yaml     # Default hyperparameters and paths
│   └── experiment_configs/     # Per-experiment configuration files
├── requirements.txt
├── setup.py (or pyproject.toml)
└── README.md
```

### 7.2 Artifact Naming Convention

> **Implementation status.** Runs 01-33 use run folders `experiments/runs/<run_id>/` (`run.yaml`, log, `results/`) with IDs such as `20261119_irg-03-classical-baselines`; see [experiments/REGISTRY.md](../experiments/REGISTRY.md). The convention below applies to the legacy `experiments/logs/` layout.

```text
experiments/models/{experiment_name}/{model_family}_{timestamp}_{dataset_version}.pkl
experiments/logs/{experiment_name}/metrics_{timestamp}.json
experiments/figures/{experiment_name}/{plot_type}_{model_family}_{timestamp}.png
```

### 7.3 Kaggle Dataset Integration

On Kaggle, datasets are mounted at `/kaggle/input/`. The plan was to:

1. Package curated ENCODE subsets as Kaggle datasets (private or public).
2. Reference genome chromosomes as a separate Kaggle dataset.
3. Use `/kaggle/working/` for outputs.
4. Kaggle notebooks should import `src/` modules via a utility dataset containing the codebase, or use `%%writefile` magic to define modules inline.

---

## 8. Notebook vs. Modular Code Structure

### 8.1 Dual-Mode Strategy

| Context | Approach |
|---------|----------|
| **Kaggle execution** | Self-contained notebooks that inline critical functions or import from a bundled `src/` package uploaded as a Kaggle dataset |
| **Local development** | Standard Python package (`src/`) with notebooks for exploration only; scripts for production runs |
| **Testing** | `pytest`-based tests in `tests/`; run locally, not on Kaggle |

### 8.2 Notebook Hygiene Rules

1. Every notebook starts with a header cell: experiment name, date, purpose, data version.
2. Notebooks must not define critical logic inline — use `src/` modules.
3. Exception: Kaggle-specific notebooks may inline code when necessary, but must clearly mark inlined sections.
4. Notebooks must be runnable top-to-bottom without manual intervention.
5. Output cells should be cleared before committing to version control.

---

## 9. Recommended Stack

### 9.1 Core Dependencies

> **Implementation status.** The pinned minimums actually used are in [requirements.txt](../requirements.txt): numpy, pandas, scipy, scikit-learn, xgboost, torch, transformers, accelerate, shap, captum, logomaker, matplotlib, seaborn, jupyter. `pysam`, `pybedtools`, `biopython`, `lightgbm` and `pyyaml` are not listed there. The version constraints in the table below are the original plan and are lower than some current pins.

| Category | Package | Version constraint | Purpose |
|----------|---------|-------------------|---------|
| **Data** | `pandas` | ≥ 1.5 | Tabular data handling |
| **Data** | `numpy` | ≥ 1.24 | Numerical computation |
| **Data** | `pysam` | ≥ 0.21 | FASTA/BAM file access |
| **Data** | `pybedtools` | ≥ 0.9 | BED file operations |
| **Data** | `biopython` | ≥ 1.81 | Sequence utilities |
| **ML** | `scikit-learn` | ≥ 1.3 | Classical ML models, metrics, preprocessing |
| **ML** | `xgboost` | ≥ 1.7 | Gradient boosting |
| **ML** | `lightgbm` | ≥ 4.0 | Alternative gradient boosting |
| **DL** | `torch` | ≥ 2.0 | CNN and attention models |
| **Interpret** | `shap` | ≥ 0.42 | SHAP values |
| **Interpret** | `captum` | ≥ 0.6 | PyTorch interpretability (saliency, IG) |
| **Viz** | `matplotlib` | ≥ 3.7 | Plotting |
| **Viz** | `seaborn` | ≥ 0.12 | Statistical visualization |
| **Tracking** | `pyyaml` | ≥ 6.0 | Configuration files |
| **Motif** | `logomaker` | ≥ 0.8 | Sequence logo visualization |

### 9.2 Optional / Later-Stage Dependencies

| Package | Purpose | When to add |
|---------|---------|-------------|
| `transformers` (HuggingFace) | Pretrained genomic model loading | Stage 3 |
| `wandb` | Experiment tracking UI | When local tracking becomes insufficient |
| `mlflow` | Alternative experiment tracking | When local tracking becomes insufficient |
| `gradio` | Simple demo UI | When a public demo is desired |
| `onnx` / `onnxruntime` | Model export for deployment | If deployment is ever needed |

---

## 10. Kaggle-Oriented Execution Pattern

### 10.1 Recommended Kaggle Setup

> **Implementation status.** Kernel sources are in [kaggle/kernels/](../kaggle/kernels/) (one folder per notebook, 01-34) and dataset definitions in [kaggle/datasets/](../kaggle/datasets/). The input names in the sketch below are illustrative; see [kaggle/README.md](../kaggle/README.md) for the datasets actually used.

```text
Kaggle Notebook
├── Inputs (mounted datasets):
│   ├── encode-regulatory-annotations-v1/    # Curated BED files
│   ├── hg38-reference-chromosomes/          # Per-chromosome FASTA
│   ├── regulatory-switch-src/               # Project source code
│   └── jaspar-motif-database/               # JASPAR PWMs
├── Working directory (/kaggle/working/):
│   ├── features/                            # Computed feature matrices
│   ├── models/                              # Trained model artifacts
│   ├── logs/                                # Experiment logs
│   └── figures/                             # Generated plots
└── Output (saved after session):
    └── [auto-saved from /kaggle/working/]
```

### 10.2 Kaggle Session Budget

Estimates made at planning time; for measured runtimes see the run records in [experiments/runs/](../experiments/runs/).

| Task | Estimated time | GPU needed? |
|------|---------------|-------------|
| Data parsing + sequence extraction | 20–40 min | No |
| k-mer feature computation (100k regions, k≤6) | 10–30 min | No (CPU) |
| One-hot encoding (100k regions × 1 kb) | 5–10 min | No |
| Logistic regression training | 1–5 min | No |
| Random forest / XGBoost training | 5–20 min | No |
| Shallow CNN training (50 epochs) | 30–90 min | Yes |
| SHAP computation (tree-based) | 10–30 min | No |
| Saliency maps (CNN, 1000 samples) | 5–15 min | Yes |
| Full pipeline | 2–4 hours | Partially |

### 10.3 Memory Management on Kaggle

- Load reference genome chromosomes individually, not the full FASTA.
- Use `float32` for features, not `float64`.
- Compute features in batches and write to disk, then load batch-by-batch.
- Use sparse matrices for high-dimensional k-mer features (k ≥ 5).
- Delete intermediate variables and call `gc.collect()` after major operations.
- For CNN: use `DataLoader` with reasonable `batch_size` (64–256) to manage GPU memory.

---

## 11. Configuration Management

### 11.1 Default Configuration File

> **Implementation status.** [configs/default_config.yaml](../configs/default_config.yaml) currently contains only the `project`, `data` and `features` sections shown below. The `splits`, `models`, `training`, `interpretability` and `paths` sections are planned but absent. The T-cell biosample (naive CD8+ T cell) used in the runs is not in the file's `cell_types` list.

```yaml
# configs/default_config.yaml
project:
  name: "regulatory-switch-discovery"
  version: "0.1.0"

data:
  genome_assembly: "hg38"
  encode_experiment_types:
    - "DNase-seq"      # Open chromatin
    - "H3K27ac"        # Active enhancer mark
    - "H3K4me3"        # Active promoter mark
  cell_types:
    - "K562"           # Primary cell type (well-annotated)
    - "GM12878"        # Secondary cell type
  region_length: 1000  # bp; fixed-length regions
  negative_strategy: "gc_matched_exclude_known"
  positive_negative_ratio: 1.0

features:
  kmer_k_values: [3, 4, 5, 6]
  include_gc_content: true
  include_dinucleotide_freq: true
  include_motif_scores: false  # Enable in Stage 2

splits:
  train_chromosomes: ["chr1","chr2","chr3","chr4","chr5","chr6","chr7",
                       "chr8","chr9","chr10","chr11","chr12","chr13","chr14","chrX"]
  val_chromosomes: ["chr15","chr16","chr17","chr18"]
  test_chromosomes: ["chr19","chr20","chr21","chr22"]

models:
  default_family: "random_forest"
  random_seed: 42

training:
  cv_folds: 5
  early_stopping_patience: 10  # For neural models

interpretability:
  shap_max_samples: 1000
  saliency_method: "integrated_gradients"
  top_k_features: 20

paths:
  raw_data: "data/raw"
  processed_data: "data/processed"
  features: "data/features"
  models: "experiments/models"
  logs: "experiments/logs"
  figures: "experiments/figures"
```

---

## 12. Security and Access Considerations

- All data is public. No authentication or access control is required for data.
- Kaggle API keys and Hugging Face tokens should be stored in Kaggle Secrets or environment variables, not hardcoded or committed.
- No PHI (Protected Health Information) is involved.
- Model artifacts do not contain sensitive information (they contain learned weights, not raw sequences).

---

## 13. Future Architecture Extensions (Later Phases Only)

> **Note**: The following are documented for planning purposes only. They are not part of the initial build. None has started; language/foundation-model work (Stage 3) is deliberately held back.

| Extension | Architecture impact | Phase |
|-----------|-------------------|-------|
| Pretrained model embeddings | New feature extraction pathway using HuggingFace transformers | Stage 3 |
| Multi-omics integration | Additional data loaders (expression, methylation) | Stage 4 |
| Web-based demo (Gradio) | New serving layer; model export to ONNX | Post-Stage 3 |
| Distributed training | Migration from Kaggle to cloud compute | Only if funded |
| Database-backed experiment tracking | Replace file-based logging with MLflow/W&B server | When team size > 5 |

---

*End of Document 03 — Technical Design Document*
*Next: [04 — Research Design Document](./04-research-design-document.md)*
