# 10 — Roadmap and Milestones

Lay out the planned 12-month delivery roadmap for "Interpretable Machine Learning for Discovering Hidden Regulatory Switches in Non-Coding DNA", with success criteria and verified status per milestone.

| Field | Value |
|-------|-------|
| Status | Active; progress table reviewed against repo evidence |
| Version | 1.1 |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | Planned milestones M1.1-M12.8 as written on 2026-06-07 (targets and criteria unchanged) plus a verified progress table; no future schedule is set here |
| Document ID | RM-001 |
| Created | 2026-06-07 |
| Related docs | [Charter](./01-project-charter.md), [Modeling Roadmap](./06-modeling-roadmap.md), [Risk Register](./09-risk-register.md) |

> **Current state (2026-12-09).** Runs 01-33 are complete and published; the authoritative record is [experiments/REGISTRY.md](../experiments/REGISTRY.md). Execution followed waves of experiments described in [novelty_and_next_experiments.md](./research/novelty_and_next_experiments.md) rather than the month-by-month plan below, and the plan's calendar targets were never mapped to dates. Language-model and foundation-model work (Phase 3 in this plan) is held back by decision and has not been started. The milestone tables below are the original plan, kept for history; see [Progress Tracking](#progress-tracking) for status.

## Contents

- [Roadmap Overview](#roadmap-overview)
- [Month 1: Foundation](#month-1-foundation)
- [Month 3: Interpretable Baseline Complete](#month-3-interpretable-baseline-complete)
- [Month 6: Deep Learning and Cross-Cell-Type Analysis](#month-6-deep-learning-and-cross-cell-type-analysis)
- [Month 12 Vision: Research-Ready Platform](#month-12-vision-research-ready-platform)
- [What "Success" Means at Each Stage](#what-success-means-at-each-stage)
- [Milestone Dependency Graph](#milestone-dependency-graph)
- [Progress Tracking](#progress-tracking)

---

## Roadmap Overview

![Gantt Chart Timeline](images/gantt_chart.png)

> The chart shows the original 2026-06-07 plan. Actual execution differs; see Progress Tracking.

---

## Month 1: Foundation

### Objective
Establish data pipeline, environment, and first baseline model.

### Milestones

| # | Milestone | Target date | Success criterion |
|---|-----------|-------------|-------------------|
| M1.1 | **Project setup complete** | Week 1 | Git repo initialized; directory structure created; requirements.txt defined; docs pack reviewed by team |
| M1.2 | **Literature survey complete** | Week 2 | ≥ 20 papers read and annotated; annotated bibliography committed |
| M1.3 | **Data pipeline functional** | Week 3 | ENCODE cCREs downloaded for K562; sequences extracted from hg38; negative set generated; chromosome-holdout split defined |
| M1.4 | **First baseline model trained** | Week 4 | Logistic regression on k=4 k-mers; AUROC computed on test set; results logged |

### Deliverables
- [ ] Repository with directory structure and documentation
- [ ] Annotated bibliography
- [ ] Data pipeline: download → parse → extract → split
- [ ] EDA notebook with data visualizations
- [ ] First experiment log (`exp_001_logistic_kmer4`)
- [ ] Experiment registry initialized

### Definition of Success at Month 1
> A reproducible pipeline that goes from raw ENCODE annotations to a trained classifier with logged metrics. At least one model produces AUROC > 0.60 (proving the task is learnable).

---

## Month 3: Interpretable Baseline Complete

### Objective
Complete Phase 1 (classical ML) with full interpretability analysis and robust validation.

### Milestones

| # | Milestone | Target date | Success criterion |
|---|-----------|-------------|-------------------|
| M3.1 | **Multi-model comparison** | Month 2, Week 2 | LogReg, RF, XGBoost trained and compared on same split; comparison table produced |
| M3.2 | **Feature importance analysis** | Month 2, Week 3 | Top-20 features extracted per model; cross-referenced with JASPAR; motif overlap table generated |
| M3.3 | **SHAP analysis complete** | Month 2, Week 4 | SHAP summary plot for XGBoost; SHAP force plots for 5 sample regions |
| M3.4 | **Negative set sensitivity analysis** | Month 3, Week 1 | Experiment E7 complete; AUROC stable (Δ < 0.05) across ≥ 2 negative sampling strategies |
| M3.5 | **k-mer resolution analysis** | Month 3, Week 1 | Experiment E3 complete; optimal k value identified |
| M3.6 | **Feature ablation study** | Month 3, Week 2 | Experiment E2 complete; contribution of each feature group quantified |
| M3.7 | **Decision Gate 1→2 passed** | Month 3, Week 3 | AUROC ≥ 0.75; interpretability verified; all gate criteria met |
| M3.8 | **Phase 1 report written** | Month 3, Week 4 | Internal report summarizing baseline results, interpretability findings, data quality assessment |

### Deliverables
- [ ] ≥ 5 completed experiments with full logging
- [ ] Model comparison table (accuracy + interpretability)
- [ ] Motif cross-reference report
- [ ] SHAP analysis artifacts
- [ ] Feature ablation results
- [ ] Negative set sensitivity analysis
- [ ] Internal Phase 1 report
- [ ] Kaggle notebook reproducing key results
- [ ] Updated experiment registry

### Definition of Success at Month 3
> At least one classical model achieves AUROC ≥ 0.75. Feature importance analysis reveals biologically plausible patterns (≥ 30% of top-20 features match known motifs). All results are reproducible. Decision Gate 1→2 is passed.

---

## Month 6: Deep Learning and Cross-Cell-Type Analysis

### Objective
Complete Phase 2 (CNN) and cross-cell-type experiments. Begin research writing.

### Milestones

| # | Milestone | Target date | Success criterion |
|---|-----------|-------------|-------------------|
| M6.1 | **Shallow CNN trained** | Month 4, Week 2 | CNN achieves AUROC ≥ 0.80 on test set; training completes on Kaggle GPU |
| M6.2 | **CNN filter analysis** | Month 4, Week 4 | First-layer filters visualized as sequence logos; ≥ 3 filters match JASPAR motifs |
| M6.3 | **Saliency / Integrated Gradients** | Month 5, Week 2 | Saliency maps generated for 100+ test regions; qualitative analysis documented |
| M6.4 | **Cross-cell-type experiment** | Month 5, Week 4 | Experiment E4 complete for K562 + GM12878; cell-type-specific motifs identified |
| M6.5 | **Element-type classification** | Month 5, Week 4 | Experiment E5 complete; enhancer vs. promoter classifier evaluated |
| M6.6 | **Accuracy vs. interpretability report** | Month 6, Week 1 | Trade-off analysis comparing all model families documented |
| M6.7 | **Decision Gate 2→3 passed** | Month 6, Week 2 | All gate criteria met; team decides whether to pursue pretrained embeddings |
| M6.8 | **Draft research manuscript (introduction + methods)** | Month 6, Week 4 | Introduction and methods sections drafted |

### Deliverables
- [ ] Trained CNN model with filter analysis
- [ ] Saliency map gallery (representative examples)
- [ ] Cross-cell-type comparison report
- [ ] Enhancer vs. promoter classification results
- [ ] Full model comparison matrix (classical + CNN)
- [ ] Accuracy-vs-interpretability analysis document
- [ ] Draft manuscript (intro + methods)
- [ ] Updated Kaggle notebooks

### Definition of Success at Month 6
> CNN achieves AUROC ≥ 0.80. Cross-cell-type analysis reveals cell-type-specific regulatory features. At least one novel (non-JASPAR) candidate motif pattern is identified by the CNN. Research manuscript is in progress.

---

## Month 12 Vision: Research-Ready Platform

> **Note (2026-12-09):** Pretrained-embedding items (M12.1, M12.2) are held back by decision; see Progress Tracking.

### Objective
Complete remaining phases (as time allows), submit or post publication, and ensure the project is documented for long-term continuity.

### Milestones (Months 7–12)

| # | Milestone | Target window | Success criterion |
|---|-----------|--------------|-------------------|
| M12.1 | **Pretrained embedding experiments** (Phase 3) | Months 7–9 | Embeddings extracted from ≥ 1 pretrained model; comparison to baselines documented |
| M12.2 | **Hybrid model** (k-mer + embedding) | Month 8–9 | Hybrid classifier evaluated; SHAP on hybrid features |
| M12.3 | **Full results manuscript** | Month 9–10 | Complete draft including results, discussion, limitations |
| M12.4 | **Model card(s)** | Month 10 | Model card for best model documenting performance, limitations, intended use |
| M12.5 | **Public code release** | Month 10 | Cleaned repository with README, license, installation instructions |
| M12.6 | **Publication submission** | Month 11 | Submitted to target venue (workshop or journal) |
| M12.7 | **Demo or visualization tool** (optional) | Month 12 | Gradio app or static HTML showing interactive regulatory predictions |
| M12.8 | **Project handoff documentation** | Month 12 | Updated all docs; contributor onboarding verified with a new team member |

### Deliverables (Months 7–12)
- [ ] Pretrained embedding comparison report
- [ ] Complete research manuscript
- [ ] Model card(s)
- [ ] Public repository release
- [ ] Submitted paper or preprint
- [ ] (Optional) Interactive demo
- [ ] Full project documentation update

### Definition of Success at Month 12
> The project has produced:
> 1. A published or submitted research paper on interpretable regulatory prediction.
> 2. A reproducible codebase usable by other researchers.
> 3. Documented evidence of regulatory switch-like sequence patterns.
> 4. A platform that can be extended by future contributors.

---

## What "Success" Means at Each Stage

| Stage | Success definition | Minimum acceptable outcome |
|-------|-------------------|---------------------------|
| **Month 1** | Pipeline works; first model trained | Data loads correctly; any AUROC > 0.5 |
| **Month 3** | Interpretable baseline with motif validation | AUROC ≥ 0.75; ≥ 3 known motifs in top-20 features |
| **Month 6** | CNN + cross-cell-type analysis | AUROC ≥ 0.80; cell-type-specific patterns documented |
| **Month 12** | Publication + reproducible platform | Paper submitted; code public; handoff-ready |

### Minimum Viable Research Contribution (MVRC)

Even if the project stops at Month 3, the following constitutes a valid research contribution:

1. Reproducible pipeline for ENCODE-based regulatory classification.
2. Multi-model comparison showing accuracy-interpretability trade-offs.
3. Feature importance analysis connecting k-mer/motif features to known biology.
4. Honest documentation of what works and what doesn't.

This can be published as a workshop paper or technical report.

---

## Milestone Dependency Graph

![Milestone Dependency Graph](images/dependency_graph.png)

---

## Progress Tracking

Status values: Done, Partial, Superseded, Not started, No evidence. Dates come from run folder names in `experiments/runs/` or git history; "run NN" refers to [experiments/REGISTRY.md](../experiments/REGISTRY.md). The deliverable checkboxes in the sections above are not updated; this table is the status record.

| Milestone | Status | Date | Evidence and notes |
|-----------|--------|------|--------------------|
| M1.1 | Done | 2026-06-15 | Docs pack committed 2026-06-07; `requirements.txt` added 2026-06-15. Team review of the docs pack is not recorded. |
| M1.2 | Partial | — | `docs/annotated_bibliography.md` is a placeholder (repeated stub entries), not a 20-paper survey. The verified literature scan is [novelty_and_next_experiments.md](./research/novelty_and_next_experiments.md) and [manuscript/references.md](./manuscript/references.md). |
| M1.3 | Done | 2026-11-19 | Runs 01-02 built and packaged the v2.1 tables with chromosome-holdout split. The earlier "K562" tables were T-cell elements and are not used. |
| M1.4 | Superseded | 2026-11-19 | The legacy `exp_001` baseline is unreliable; run 03 (LR, RF, XGBoost on k-mers) replaces it. |
| M3.1 | Done | 2026-11-19 | Run 03. |
| M3.2 | Partial | 2026-11-19 | CNN filter-to-JASPAR matching under FDR control is run 10; a top-20 k-mer-to-JASPAR overlap table is not recorded in the repo. |
| M3.3 | Partial | 2026-11-19 | Multiclass SHAP is run 12; the five force plots in the criterion are not verified. |
| M3.4 | Done, criterion not met | 2026-11-19 | Run 03 compared negative strategies; AUROC is not stable across them (random 0.93-0.96 vs GC-matched 0.82-0.87), so the "Δ < 0.05" gate fails. This was the central finding, not a defect. |
| M3.5 | Done | 2026-11-20 | k-mer sweep in run 03; 8-mer and spaced k-mers in run 15 (6-mers remain best). |
| M3.6 | Partial | 2026-11-19 | CpG ablation is run 05 and repeat control is run 08; the original E2 feature-group ablation (k-mer, +GC, +motif) is not recorded. |
| M3.7 | Superseded | — | `docs/gate_1_to_2.md` records "approved" without a date and was written on legacy results. It was not re-assessed on the v2.1 tables. |
| M3.8 | Superseded | — | `docs/phase1_internal_report.md` reports legacy numbers (chr22 table). The current Phase 1 write-up is `docs/results/phase1_unified_baselines.md`. |
| M6.1 | Done | 2026-11-19 | Runs 06 (epoch-capped) and 07 (tuned) on Kaggle GPU. |
| M6.2 | Done, interpretation limited | 2026-11-19 | Run 10: 16 of 3,699 filters (0.4%) match a JASPAR motif at q < 0.05, so the numeric "≥ 3 filters" criterion is met, but this does not support a motif-discovery claim (see run 20 for matcher sensitivity). |
| M6.3 | Partial | 2026-12-03 | CNN attribution is used in run 25; a saliency gallery for 100+ test regions is not recorded. |
| M6.4 | Done | 2026-11-19 | Runs 03-04 (cross-biosample transfer; T cell, K562, GM12878). HepG2 was not used. |
| M6.5 | Done | 2026-11-19 | Run 12 (PLS / pELS / dELS multiclass) replaces the planned enhancer-vs-promoter classifier. |
| M6.6 | Partial | 2026-11-20 | Accuracy comparisons are in runs 07, 09, 11, 13 and 23; a single trade-off document is not recorded. |
| M6.7 | Superseded | — | Gate 2→3 outcome is not recorded in the repo; foundation-model work is held back by decision. |
| M6.8 | Done | 2026-12-06 | Manuscript drafts (introduction, methods, results, abstract, discussion, related work) are in `docs/manuscript/`; they are drafts for author review. |
| M12.1 | Not started | — | Held back by decision (planning only, W4.1). Legacy embedding experiments `exp_008` and `exp_009` are not reproducible and are not cited. |
| M12.2 | Not started | — | Depends on M12.1. |
| M12.3 | Partial | 2026-12-06 | First drafts of all sections exist; they need author review (`docs/manuscript/README.md`). |
| M12.4 | Partial | — | Hugging Face model repositories exist and each card states its licence and limitations (README); a model card for a single "best model" is not recorded. |
| M12.5 | Partial | — | README, MIT `LICENSE`, `requirements.txt` and `CONTRIBUTING.md` exist. <!-- TODO(verify): confirm the GitHub repository visibility and the release date. --> |
| M12.6 | Not started | — | No submission or preprint is recorded in the repo. |
| M12.7 | No evidence | — | No demo or visualisation tool is recorded. |
| M12.8 | Partial | — | `docs/12-contributor-onboarding.md` and `CONTRIBUTING.md` exist; verification with a new team member is not recorded. |

---

*End of Document 10 — Roadmap and Milestones*

Next: [11 — Glossary & Project Memory](./11-glossary-project-memory.md)
