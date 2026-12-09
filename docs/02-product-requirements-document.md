# 02 - Product Requirements Document (PRD)

Purpose: specify the requirements for the interpretable regulatory-genomics research pipeline: users, use cases, features, requirements and acceptance criteria.

| Field | Value |
|-------|-------|
| Status | Living document. Original requirements preserved; implementation status added 2026-12-09 in [Section 13](#13-implementation-status-2026-12-09) |
| Version | 1.0 (status section added 2026-12-09) |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | Researcher personas, use cases, features, functional and non-functional requirements, acceptance criteria |
| Document ID | PRD-001 |
| Created | 2026-06-07 |
| Related docs | [Charter](./01-project-charter.md), [Technical Design](./03-technical-design-document.md), [Research Design](./04-research-design-document.md) |

> **Current state (2026-12-09).** Runs 01-33 are complete and published ([registry](../experiments/REGISTRY.md), [results](./results/)). The project's working question has narrowed to shortcut-controlled evaluation of k-mer and CNN models on ENCODE cCREs ([README](../README.md)). The requirements below are the original plan; the registry wins where they disagree. Phase 3 (pretrained embeddings, F-ML-06, AC-3.x) is on hold by decision and has not been started.

## Contents

1. [Overview](#1-overview)
2. [User Types / Researcher Personas](#2-user-types--researcher-personas)
3. [Problem to Solve](#3-problem-to-solve)
4. [Use Cases](#4-use-cases)
5. [Core Features](#5-core-features)
6. [Data Inputs](#6-data-inputs)
7. [Outputs](#7-outputs)
8. [Functional Requirements](#8-functional-requirements)
9. [Non-Functional Requirements](#9-non-functional-requirements)
10. [Assumptions](#10-assumptions)
11. [Dependencies](#11-dependencies)
12. [Acceptance Criteria](#12-acceptance-criteria)
13. [Implementation Status (2026-12-09)](#13-implementation-status-2026-12-09)

---

## 1. Overview

This document specifies the product requirements for an interpretable ML research pipeline that predicts regulatory activity in non-coding DNA and explains which sequence features contribute to that prediction. The "product" is a research workbench — initially a collection of Kaggle notebooks and supporting modules — that evolves into a documented, modular platform for regulatory genomics research.

The system consumes publicly annotated genomic regions (e.g., from ENCODE), extracts DNA sequences, engineers or learns features, trains interpretable classifiers, and produces both predictions and interpretability outputs (motif importance rankings, feature contributions, attribution maps).

---

## 2. User Types / Researcher Personas

| Persona | Description | Primary needs |
|---------|-------------|---------------|
| **Core Builder** | CS undergraduate on the project team. Strong in Python/ML, learning genomics. | Clear task definitions, runnable notebooks, modular code, fast iteration. |
| **Research Advisor** | Faculty member or senior researcher providing scientific oversight. | Sound methodology, interpretable results, publication-quality figures, reproducibility. |
| **Future Contributor** | Student joining the project mid-stream. | Onboarding docs, protected scope, clear code structure, safe contribution paths. |
| **External Researcher** | Computational biologist or bioinformatician evaluating or reusing the pipeline. | Reproducible results, well-documented data processing, downloadable artifacts, honest claims. |
| **Demo Viewer** | Non-specialist viewing a project presentation or poster. | Clear visualizations, intuitive explanations of regulatory switch concept, no jargon overload. |

---

## 3. Problem to Solve

Researchers need tools that can:

1. **Scan** large catalogs of non-coding genomic regions and predict which ones have regulatory activity.
2. **Explain** predictions by attributing importance to specific sequence features (motifs, k-mers, local patterns).
3. **Compare** interpretability outputs across cell types, model families, and experimental conditions.
4. **Operate** within student-accessible compute constraints (Kaggle notebooks, no multi-GPU clusters).

Existing large-scale genomic models provide strong accuracy but lack interpretability and require infrastructure beyond the team's access. Existing classical approaches are interpretable but may miss complex patterns. This project occupies the middle ground.

---

## 4. Use Cases

### UC-1: Regulatory Region Classification

- **Actor:** Core Builder / Research Advisor
- **Flow:** User provides a set of non-coding genomic coordinates → system extracts sequences → system runs trained classifier → system returns regulatory/non-regulatory predictions with confidence scores.
- **Output:** Prediction table (region ID, prediction label, probability, cell-type context).

### UC-2: Motif Importance Analysis

- **Actor:** Core Builder / Research Advisor
- **Flow:** User selects a predicted-regulatory region → system runs interpretability module → system identifies top contributing sequence features → system cross-references with known motif databases.
- **Output:** Ranked feature importance list, motif logos (if applicable), overlap with JASPAR/HOCOMOCO motifs.

### UC-3: Cross-Cell-Type Comparison

- **Actor:** Research Advisor / External Researcher
- **Flow:** User selects two or more cell types → system runs classifiers trained per cell type → system compares which motifs are important in each → system highlights cell-type-specific regulatory patterns.
- **Output:** Comparative motif importance table, differential feature heatmap.

### UC-4: Model Benchmarking

- **Actor:** Core Builder
- **Flow:** User defines a set of models (logistic regression, random forest, CNN, etc.) → system trains all on the same data split → system produces a standardized evaluation report.
- **Output:** AUROC, AUPRC, accuracy, F1 per model; interpretability comparison matrix.

### UC-5: Reproducible Experiment Execution

- **Actor:** Core Builder / Future Contributor
- **Flow:** User opens a Kaggle notebook → notebook loads data from versioned dataset → notebook trains model with logged hyperparameters → notebook saves metrics and artifacts to designated output.
- **Output:** Logged experiment, saved model, reproducible notebook.

### UC-6: Research Report Generation

- **Actor:** Research Advisor
- **Flow:** User triggers report generation → system aggregates experiment results, top motifs, model comparisons → system produces a structured markdown or HTML report.
- **Output:** Formatted research summary with tables, figures, and interpretability highlights.

---

## 5. Core Features

### 5.1 Data Pipeline

| Feature | Description | Priority |
|---------|-------------|----------|
| F-DP-01 | Download and parse ENCODE regulatory annotations (BED/narrowPeak format) | P0 (must-have) |
| F-DP-02 | Extract DNA sequences for annotated regions from a reference genome (hg38) | P0 |
| F-DP-03 | Generate matched negative (non-regulatory) regions with configurable sampling strategy | P0 |
| F-DP-04 | One-hot encode DNA sequences | P0 |
| F-DP-05 | Compute k-mer frequency features for arbitrary k | P0 |
| F-DP-06 | Compute GC content, sequence complexity, and dinucleotide frequencies | P1 (should-have) |
| F-DP-07 | Scan sequences against known motif databases (JASPAR PWMs) | P1 |
| F-DP-08 | Cache preprocessed data to avoid redundant computation | P1 |
| F-DP-09 | Support multiple genome assemblies (hg38 primary, mm10 later) | P2 (nice-to-have) |

### 5.2 Modeling

| Feature | Description | Priority |
|---------|-------------|----------|
| F-ML-01 | Logistic regression on k-mer/motif features | P0 |
| F-ML-02 | Random forest on k-mer/motif features | P0 |
| F-ML-03 | Gradient-boosted trees (XGBoost/LightGBM) on engineered features | P0 |
| F-ML-04 | Shallow 1D CNN on one-hot encoded sequences | P1 |
| F-ML-05 | Lightweight attention-based model (only if compute allows) | P2 |
| F-ML-06 | Pretrained embedding + simple classifier (Stage 3 exploration) | P2 |
| F-ML-07 | Hyperparameter tuning with logged search | P1 |
| F-ML-08 | Ensemble or stacking of multiple model families | P2 |

### 5.3 Interpretability

| Feature | Description | Priority |
|---------|-------------|----------|
| F-IX-01 | Feature importance from tree-based models (Gini / permutation importance) | P0 |
| F-IX-02 | Logistic regression coefficient analysis | P0 |
| F-IX-03 | k-mer importance ranking and visualization | P0 |
| F-IX-04 | SHAP values for tree-based and linear models | P1 |
| F-IX-05 | Saliency maps / integrated gradients for CNN models | P1 |
| F-IX-06 | Motif enrichment analysis on high-importance regions | P1 |
| F-IX-07 | Attention visualization (only if attention model is used) | P2 |
| F-IX-08 | Cross-cell-type motif comparison | P1 |
| F-IX-09 | Automated motif-to-TF mapping via JASPAR/HOCOMOCO lookup | P2 |

### 5.4 Evaluation & Reporting

| Feature | Description | Priority |
|---------|-------------|----------|
| F-EV-01 | AUROC, AUPRC, accuracy, precision, recall, F1 computation | P0 |
| F-EV-02 | Confusion matrix and classification report generation | P0 |
| F-EV-03 | Cross-validation support (stratified k-fold) | P0 |
| F-EV-04 | Chromosome-holdout evaluation (to prevent spatial leakage) | P1 |
| F-EV-05 | Model comparison dashboard (table or notebook-rendered) | P1 |
| F-EV-06 | Automated research report generation (markdown) | P2 |

### 5.5 Experiment Management

| Feature | Description | Priority |
|---------|-------------|----------|
| F-EM-01 | Experiment naming convention enforcement | P0 |
| F-EM-02 | Hyperparameter and metric logging (CSV or JSON) | P0 |
| F-EM-03 | Model artifact saving with version tags | P1 |
| F-EM-04 | Notebook-to-script conversion support | P1 |
| F-EM-05 | Integration with Weights & Biases or MLflow (optional) | P2 |

---

## 6. Data Inputs

| Input | Format | Source | Size estimate |
|-------|--------|--------|---------------|
| Regulatory region annotations | BED / narrowPeak | ENCODE portal | ~50–500 MB per experiment type |
| Reference genome (hg38) | FASTA | UCSC / NCBI | ~3.1 GB (can use per-chromosome files) |
| Known TF motifs | PFM / MEME | JASPAR / HOCOMOCO | ~10 MB |
| Gene annotations | GTF / GFF3 | GENCODE | ~50 MB |
| (Later) Expression data | TSV / HDF5 | GTEx / GEO | Variable |

---

## 7. Outputs

| Output | Format | Consumer |
|--------|--------|----------|
| Prediction table | CSV / Parquet | All personas |
| Feature importance rankings | CSV + plots (PNG/SVG) | Builder, Advisor |
| Motif analysis report | Markdown + figures | Advisor, External Researcher |
| Model performance summary | CSV + plots | Builder, Advisor |
| Trained model artifacts | Pickle / ONNX / PyTorch checkpoint | Builder |
| Experiment logs | JSON / CSV | Builder |
| Interpretability visualizations | PNG / SVG / HTML | All personas |
| Research report | Markdown / PDF | Advisor, External Researcher |

---

## 8. Functional Requirements

| ID | Requirement | Linked feature |
|----|-------------|----------------|
| FR-01 | The system shall accept ENCODE BED files as input and extract corresponding DNA sequences from a reference genome. | F-DP-01, F-DP-02 |
| FR-02 | The system shall generate negative (non-regulatory) regions matched by chromosome distribution, length, and GC content. | F-DP-03 |
| FR-03 | The system shall compute k-mer frequency vectors for configurable values of k (default: k=3,4,5,6). | F-DP-05 |
| FR-04 | The system shall train at least three model families (logistic regression, random forest, gradient boosting) on the same data split and report standardized metrics. | F-ML-01–03, F-EV-01 |
| FR-05 | The system shall produce per-feature importance scores for every trained model. | F-IX-01–03 |
| FR-06 | The system shall support chromosome-holdout evaluation to mitigate spatial data leakage. | F-EV-04 |
| FR-07 | The system shall log all experiment hyperparameters and results to a structured file. | F-EM-02 |
| FR-08 | The system shall produce SHAP value plots for at least one model family. | F-IX-04 |
| FR-09 | The system shall generate a comparative report ranking models by AUROC and interpretability utility. | F-EV-05 |
| FR-10 | The system shall support saving and loading trained models for re-use without retraining. | F-EM-03 |

---

## 9. Non-Functional Requirements

| ID | Requirement | Metric |
|----|-------------|--------|
| NFR-01 | **Kaggle Compatibility**: All P0 and P1 features must execute within a single Kaggle notebook session. | Runs within 16 GB RAM, 1 GPU, 12 hr session |
| NFR-02 | **Reproducibility**: Given the same data version and random seed, results must be reproducible. | Bit-identical metrics on re-run |
| NFR-03 | **Modularity**: Code must be organized into reusable modules, not monolithic notebooks. | ≥ 5 importable modules |
| NFR-04 | **Documentation**: Every public function must have a docstring; every module must have a README. | 100% public API documentation |
| NFR-05 | **Performance**: Full pipeline (data load → train → evaluate → interpret) must complete in < 4 hours on Kaggle GPU. | Wall-clock time |
| NFR-06 | **Data integrity**: No train/test leakage by region overlap or chromosome proximity. | Verified by chromosome-holdout scheme |
| NFR-07 | **Extensibility**: Adding a new model family must require ≤ 1 new file and ≤ 20 lines of integration code. | Measured by adding a dummy model |

---

## 10. Assumptions

| ID | Assumption |
|----|------------|
| A-01 | ENCODE data remains publicly available under its current data use policy. |
| A-02 | Kaggle free-tier GPU access remains available with at least current quotas. |
| A-03 | The hg38 reference genome is the appropriate assembly for initial work. |
| A-04 | k-mer frequencies (k ≤ 6) capture sufficient signal for a baseline regulatory classifier. |
| A-05 | Known TF motif databases (JASPAR, HOCOMOCO) are sufficient for motif cross-referencing. |
| A-06 | Chromosome-holdout is an acceptable strategy for reducing spatial leakage. |
| A-07 | The team has sufficient Python/ML skill to implement the pipeline without extensive bioinformatics mentorship. |

---

## 11. Dependencies

| Dependency | Type | Risk if unavailable |
|------------|------|---------------------|
| ENCODE portal API / downloads | Data | Cannot build dataset; use cached snapshots |
| hg38 FASTA (UCSC/NCBI) | Data | Cannot extract sequences; pre-extract and cache |
| Kaggle GPU runtime | Compute | Fall back to CPU-only or Google Colab |
| Python scientific stack (NumPy, pandas, scikit-learn, XGBoost) | Software | Core dependency; stable and well-maintained |
| Biopython / pysam / pybedtools | Software | Needed for genomic data handling; installable on Kaggle |
| SHAP library | Software | Needed for interpretability; installable on Kaggle |
| PyTorch (for CNN models) | Software | Available on Kaggle by default |
| JASPAR motif database | Data | Needed for motif cross-referencing; downloadable |

---

## 12. Acceptance Criteria

### Phase 1 (Baseline)

| Criterion | Verification |
|-----------|-------------|
| AC-1.1 | A regulatory vs. non-regulatory classifier achieves AUROC ≥ 0.75 on ENCODE-derived test data. |
| AC-1.2 | Feature importance output identifies at least 5 biologically plausible k-mers or motifs. |
| AC-1.3 | The pipeline runs end-to-end in a single Kaggle notebook within the session time limit. |
| AC-1.4 | All experiments are logged with hyperparameters, metrics, and data version. |
| AC-1.5 | A negative-region generation strategy is implemented and documented. |

### Phase 2 (Research-Grade)

| Criterion | Verification |
|-----------|-------------|
| AC-2.1 | At least 3 model families benchmarked on the same data split with standardized metrics. |
| AC-2.2 | AUROC ≥ 0.80 achieved by at least one model. |
| AC-2.3 | SHAP or saliency-based interpretability available for at least one model. |
| AC-2.4 | Cross-cell-type experiment completed for at least 2 cell types. |
| AC-2.5 | Chromosome-holdout evaluation implemented and reported. |

### Phase 3 (Extension)

| Criterion | Verification |
|-----------|-------------|
| AC-3.1 | Pretrained genomic embeddings (e.g., from DNABERT-2 or Nucleotide Transformer) integrated as features. |
| AC-3.2 | Accuracy comparison between pretrained-embedding classifiers and interpretable baselines documented. |
| AC-3.3 | At least one interpretability mechanism applied to the pretrained pipeline. |

---

## 13. Implementation Status (2026-12-09)

Status of selected requirements, checked against the repository. Items not listed are not verified. Source of truth: [registry](../experiments/REGISTRY.md) and [results](./results/).

| Requirement | Status | Evidence |
|-------------|--------|----------|
| F-ML-01 to F-ML-03, FR-04 | Met (XGBoost; LightGBM not used) | Logistic regression, random forest and XGBoost on k-mer features, run 03 ([write-up](./results/phase1_unified_baselines.md)) |
| F-ML-04 | Met | Shallow CNN, runs 06-07 ([cnn_tuned](./results/cnn_tuned.md)) |
| F-ML-05 | Met (attention CNN) | AttnCNN in runs 06-07 and later |
| F-ML-06, AC-3.1 to AC-3.3 | Not started (on hold by decision) | [Registry](../experiments/REGISTRY.md), "Still not done" |
| F-DP-07, F-IX-06 | Met in part | Filter-to-JASPAR matching with a project-specific matcher, not Tomtom ([run 10](./results/motif_fdr.md)) |
| F-IX-04, FR-08 | Met | SHAP, runs 12 and later ([write-up](./results/multiclass_shap.md)) |
| F-IX-05 | Not verified | `src/interpret/cnn_interpretability.py` exists. <!-- TODO(verify): confirm saliency / integrated-gradients outputs in a recorded run --> |
| F-IX-08, AC-2.4 | Met | Three biosamples (naive CD8+ T cell, K562, GM12878); cross-biosample transfer in runs 03-04 |
| F-IX-09, A-05 | Not verified for HOCOMOCO | Only JASPAR (2024 release dataset `irg-jaspar2024`) is used in recorded runs. <!-- TODO(verify): confirm HOCOMOCO is not used --> |
| F-EV-04, FR-06, NFR-06, AC-2.5 | Met | Split by chromosome: train chr1-14, X, Y; validation chr15-18; test chr19-22. Beyond chromosome holdout, [run 26](./results/clustered_resplit.md) and [run 31](./results/cluster_control_w33.md) test homology leakage with a clustered split |
| F-EV-03 | Not verified | <!-- TODO(verify): confirm whether stratified k-fold cross-validation is used anywhere --> |
| FR-02, F-DP-03 | Changed | Three negative strategies per biosample; `gc_matched` is the primary set, random negatives are not used as the headline. Evaluation also uses GC+CpG and GC+CpG+repeat matched test sets ([README](../README.md)) |
| FR-03 | Met | k-mer frequency vectors for k = 3-6 ([manuscript methods](./manuscript/02_methods.md)); k = 8 and spaced k-mers were also tried ([run 15](./results/longk_xgb.md)) |
| FR-07, F-EM-02 | Met | Each run folder holds `run.yaml`, a log and result files under `experiments/runs/` |
| F-EM-05 (W&B / MLflow) | Not used | No use found in the repository. <!-- TODO(verify): confirm no W&B / MLflow integration --> |
| AC-1.1 | Met | AUROC 0.82-0.87 with GC-matched negatives |
| AC-2.2 | Met on full test sets | AUROC 0.82-0.87; lower on matched sets (a further 0.09-0.17 drop with GC+CpG matching) |
| AC-2.1 | Met | Logistic regression, random forest, XGBoost and two CNNs on the same split |
| NFR-01 | Met | Experiments run on Kaggle T4 GPU or CPU ([README](../README.md)) |
| NFR-02 | Not verified | Bit-identical re-run was not checked in general; one re-score reproduced recorded AUROCs within 4.71e-08 ([run 17](./results/longk_rescore.md)) |
| NFR-03 | Partly met | `src/` has five subpackages (`data`, `features`, `interpret`, `models`, `tracking`); some experiments live in notebooks under `kaggle/kernels/` |

Interpretation note: several early claims were corrected by later runs (for example the legacy "K562" tables were T-cell elements, and Discussion #11's motif claim was not supported by run 10). Read the registry before citing a result.

End of Document 02 - Product Requirements Document. Next: [03 - Technical Design Document](./03-technical-design-document.md).
