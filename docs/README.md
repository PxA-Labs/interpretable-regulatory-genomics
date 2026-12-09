# Project Documentation Index

Index of the project-definition pack, the results write-ups and the supporting material in this directory.

| Field | Value |
|-------|-------|
| Status | Active index; documents 01-12 are the original planning pack (2026-06-07) and are not updated with results |
| Version | 1.0 |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | Navigation of everything under `docs/` |

## Contents

- [Current sources of truth](#current-sources-of-truth)
- [Project-definition pack](#project-definition-pack)
- [How to use the pack](#how-to-use-the-pack)
- [Scope lock](#scope-lock-reproduced-for-visibility)
- [Other documentation](#other-documentation)

## Interpretable Machine Learning for Discovering Hidden Regulatory Switches in Non-Coding DNA

> **Project identity**: A Kaggle-friendly, interpretable ML research pipeline for identifying candidate regulatory switch-like patterns in non-coding DNA, built on public datasets such as ENCODE.

## Current sources of truth

The planning pack below records the original design. For current results and decisions, use:

- [README.md](../README.md) for the project summary and headline findings.
- [experiments/REGISTRY.md](../experiments/REGISTRY.md) for the authoritative list of runs.
- [results/](results/) for one write-up per experiment.

## Project-definition pack

Each document is self-contained but cross-referential. Together they form the operating manual for the project.

| # | Document | Purpose | File |
|---|----------|---------|------|
| 01 | [Project Charter](./01-project-charter.md) | Problem, vision, mission, goals, constraints | `01-project-charter.md` |
| 02 | [Product Requirements Document](./02-product-requirements-document.md) | Features, use cases, requirements, acceptance criteria | `02-product-requirements-document.md` |
| 03 | [Technical Design Document](./03-technical-design-document.md) | Architecture, pipelines, stack, execution patterns | `03-technical-design-document.md` |
| 04 | [Research Design Document](./04-research-design-document.md) | Hypotheses, experiments, baselines, evaluation | `04-research-design-document.md` |
| 05 | [Dataset Strategy](./05-dataset-strategy.md) | Data sources, labels, splits, preprocessing, ethics | `05-dataset-strategy.md` |
| 06 | [Modeling Roadmap](./06-modeling-roadmap.md) | Phased model plan, decision gates | `06-modeling-roadmap.md` |
| 07 | [Compute & Feasibility Memo](./07-compute-feasibility-memo.md) | Why feasible, what Kaggle supports, bottlenecks | `07-compute-feasibility-memo.md` |
| 08 | [Experiment Tracking & MLOps Lite](./08-experiment-tracking-mlops.md) | Conventions, reproducibility, versioning | `08-experiment-tracking-mlops.md` |
| 09 | [Risk Register](./09-risk-register.md) | Risks, mitigations, fallback plans | `09-risk-register.md` |
| 10 | [Roadmap & Milestones](./10-roadmap-milestones.md) | 1/3/6/12-month plans, success criteria | `10-roadmap-milestones.md` |
| 11 | [Glossary & Project Memory](./11-glossary-project-memory.md) | Definitions, locked decisions, forbidden scope | `11-glossary-project-memory.md` |
| 12 | [Contributor Onboarding Brief](./12-contributor-onboarding.md) | How to join, what's decided, expectations | `12-contributor-onboarding.md` |

## How to use the pack

1. **New contributors** — start with Document 12 (Onboarding Brief), then read Document 01 (Charter) and Document 11 (Glossary).
2. **Technical contributors** — additionally read Documents 03, 05, 06, and 08.
3. **Research contributors** — additionally read Documents 04, 05, and 06.
4. **Project leads / advisors** — read Documents 01, 02, 09, and 10 for governance and milestones.

## Scope lock (reproduced for visibility)

- **Domain**: Non-coding regulatory genomics.
- **Core Objective**: Discover and interpret candidate regulatory switch-like patterns in non-coding DNA.
- **Early Execution Environment**: Kaggle-friendly.
- **Early Model Philosophy**: Interpretable and lightweight first.
- **Large Genomic Transformer Training**: Out of scope for initial build because of compute limits.
- **Preferred Data Sources**: Public datasets such as ENCODE.
- **Long-Term Evolution**: Stronger models, richer interpretation, broader generalization — but only after a working baseline exists.

## Other documentation

| Path | Content |
|------|---------|
| [results/](results/) | Per-experiment write-ups |
| [manuscript/](manuscript/README.md) | Manuscript draft |
| [data/DATA_CARD.md](data/DATA_CARD.md) | Data card for the ENCODE regulatory-element tables |
| [figures/](figures/README.md) | Figures regenerated from committed run records |
| [research/novelty_and_next_experiments.md](research/novelty_and_next_experiments.md) | Literature scan and prioritised experiment programme |
| [annotated_bibliography.md](annotated_bibliography.md) | Annotated bibliography |
| [phase1_internal_report.md](phase1_internal_report.md), [gate_1_to_2.md](gate_1_to_2.md), [phase3_discussion.md](phase3_discussion.md) | Phase reports and decision gate |
| [phase1_phase2_completion_checklist.md](phase1_phase2_completion_checklist.md) | Phase 1 and 2 completion checklist |
| [discussions/](discussions/README.md) | Archive of GitHub Discussions |
| [sessions/](sessions/) | Cleaned session transcripts |
