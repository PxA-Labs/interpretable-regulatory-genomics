# Interpretable Regulatory Genomics

**Shortcut-controlled evaluation and interpretation of sequence models for ENCODE candidate cis-regulatory elements (cCREs)**

This project asks a narrow question and tries to answer it carefully: when a model separates ENCODE SCREEN v4 cCREs (promoter-like PLS, proximal enhancer-like pELS, distal enhancer-like dELS) from non-regulatory DNA, how much of that performance comes from sequence composition (GC, CpG, repeat content) rather than regulatory sequence grammar, and what do the models learn beyond composition? It compares k-mer logistic regression, random forest and XGBoost with two small CNNs under composition-matched test sets, tuning-parity checks and precommitted hypotheses, and reports null and negative results as such.

Everything heavy runs on Kaggle (T4 GPU or CPU); nothing here needs more than free-tier compute.

> [!NOTE]
> Notebooks 01-29 are complete and their results are recorded in [experiments/REGISTRY.md](experiments/REGISTRY.md). The earlier "Phase 1-3" notebooks in `notebook/` and the numbers they produced are legacy: they were built from tables later found to be T-cell elements, and are not cited anywhere below. Language-model (foundation-model) work is deliberately on hold.

> [!TIP]
> Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Data and protocol

- **Elements:** ENCODE SCREEN v4 cCREs (PLS, pELS, dELS), GRCh38, 1,000 bp windows. Biosamples: naive CD8+ T cell, K562 and GM12878.
- **Tables:** v2.1, three negative strategies per biosample; `gc_matched` is the primary set. Random negatives inflate scores and are not used as the headline.
- **Split (by chromosome):** train chr1-14, X, Y; validation chr15-18; test chr19-22.
- **Matched test sets:** GC+CpG (8x8 bins) and GC+CpG+repeat (6x6x6 bins), so that composition alone scores about 0.5.
- **Statistics:** seed-averaged ensembles, window bootstrap (test-sampling noise only), chromosome-cluster bootstrap, hypotheses and decision rules written in the notebook header before the run.
- **Reproducibility:** every run has a folder under [experiments/runs/](experiments/runs/) (`run.yaml`, log, small result files), a write-up in [docs/results/](docs/results/) and a row in the [registry](experiments/REGISTRY.md).

## What the results say so far

Read the write-up behind each line before quoting a number; caveats live there.

- **Composition shortcuts are large.** Random negatives give AUROC 0.93-0.96, GC-matched negatives 0.82-0.87; matching on GC and CpG lowers AUROC by a further 0.09-0.17 ([03](docs/results/phase1_unified_baselines.md), [05](docs/results/cpg_ablation.md)). Repeat matching costs only 0.010-0.025 ([08](docs/results/repeat_control.md)).
- **Tuned XGBoost on 6-mers is a strong baseline.** After tuning parity most of the CNN advantage disappears ([09](docs/results/xgb_tuned.md), [11](docs/results/xgb_wide.md)). The exception is GM12878, where the CNNs stay ahead on matched sets (+0.012 / +0.020) and the gap is real beyond test-sampling noise ([13](docs/results/wave1_uncertainty.md)).
- **That GM12878 edge is not explained by longer k-mers or by long-range order.** It survives block shuffles of 100-250 bp and vanishes under k-let shuffles ([14](docs/results/shuffle_ladder.md)); 8-mer and spaced-k-mer XGBoost are worse than 6-mers ([15](docs/results/longk_xgb.md)); under equal random-search budgets the CNN-minus-XGBoost gap does not close (GM12878 only, [23](docs/results/tuning_budget.md)).
- **Negatives are not clean.** 5-10% of negatives are cCREs of another biosample and score higher beyond composition ([13](docs/results/wave1_uncertainty.md)).
- **Specificity within a class is hard.** Sequence does not beat a 3-feature composition model for dELS specificity; pairwise biosample difficulty follows lineage distance ([19](docs/results/specificity_w21.md)).
- **Interpretability claims need care.** 0.4% of CNN filters match JASPAR motifs under FDR control ([10](docs/results/motif_fdr.md)); the planted-motif calibration shows this rules out strong, frequent motifs but not weak or rare ones ([20](docs/results/planted_motif_w13.md)). SHAP drivers form a CpG gradient across PLS, pELS and dELS ([12](docs/results/multiclass_shap.md)); the label definition itself is partly circular with CpG ([28](docs/results/cpg_bio_followup.md)).
- **Further checks:** shortcut-reliance score ([21](docs/results/shortcut_reliance_w22.md), rank stability fails), planted grammar ([22](docs/results/planted_grammar.md)), K562 functional labels ([24](docs/results/k562_functional.md)), conservation ([25](docs/results/conservation.md)), clustered re-split ([26](docs/results/clustered_resplit.md)), training-time debiasing ([27](docs/results/debiasing.md)), learning curves ([29](docs/results/learning_curves.md)), independent re-score of the long-k models ([17](docs/results/longk_rescore.md)).

**Known limits.** Several experiments cover GM12878 only, use reduced grids or a single seed per trial, and rely on cCRE annotations as labels (which come from the same marks used to define them). The full W4.4 learning-curve grid, a label-stratified cluster control and foundation-model probes have not been run.

## Published artefacts

All repositories are in the [PxALabs](https://huggingface.co/PxALabs) organisation on Hugging Face.

| Collection | Contents |
|---|---|
| [Models](https://huggingface.co/collections/PxALabs/irg-models-encode-ccre-classifiers-6b008db8c3016e077e917334) | `irg-cnn-baselines`, `irg-xgboost-baselines`, `irg-xgboost-wide`, `irg-xgboost-longk`, `irg-planted-grammar`, `irg-tuning-budget`, `irg-debiased`, `irg-clustered-resplit-models` |
| [Datasets](https://huggingface.co/collections/PxALabs/irg-datasets-encode-ccre-tables-and-run-records-6b008db9bca5bfeb211c65e0) | `encode-regulatory-elements`, `irg-experiment-runs`, `irg-repeat-coverage`, `irg-jaspar2024`, `irg-conservation-phylop`, `irg-cluster-assignments` |

Licences: project code and models are MIT; the project's own tables, run records and result files are CC BY 4.0. Underlying data keep their sources' terms: ENCODE asks for citation and accession numbers (see the [ENCODE data-use policy](https://www.encodeproject.org/help/citing-encode/)), UCSC tracks should be credited, and `irg-repeat-coverage` is marked `other` while the RepeatMasker library terms are unresolved. Each card states its own licence and limitations.

## Notebooks

Experiments are Kaggle notebooks under [kaggle/kernels/](kaggle/kernels/), one folder per run (`NN-name/`, with a `.py` source, the built `.ipynb` and `kernel-metadata.json`). Notebooks named `NNb-push-...` publish a run's outputs to Hugging Face from inside Kaggle using a Kaggle Secret; no token is stored in the repository. Build a notebook from its source with `python tools/notebook_utils/py2nb.py SRC.py OUT.ipynb`.

The legacy phase notebooks in [notebook/](notebook/) are kept for history only.

## Documentation

All specifications are written in Markdown inside [docs/](docs/) and render natively on GitHub:

- [01-Project Charter](docs/01-project-charter.md) — Problem statement, vision, goals, non-goals, and constraints.
- [02-Product Requirements Document](docs/02-product-requirements-document.md) — User personas, use cases, and acceptance criteria.
- [03-Technical Design Document](docs/03-technical-design-document.md) — System architecture, data flow, and pipeline layers.
- [04-Research Design Document](docs/04-research-design-document.md) — Scientific hypotheses, evaluation matrix, and experiments.
- [05-Dataset Strategy](docs/05-dataset-strategy.md) — Data acquisition, labelling, leakage prevention, and QC checks.
- [06-Modeling Roadmap](docs/06-modeling-roadmap.md) — Phase-wise modeling plan and baseline configurations.
- [07-Compute Feasibility Memo](docs/07-compute-feasibility-memo.md) — Compute budget and resource constraints.
- [08-Experiment Tracking & MLOps](docs/08-experiment-tracking-mlops.md) — Notebook hygiene, config structures, and reproducibility.
- [09-Risk Register](docs/09-risk-register.md) — Scientific, modeling, and timeline risks with mitigations.
- [10-Roadmap & Milestones](docs/10-roadmap-milestones.md) — 12-month delivery roadmap and check-off criteria.
- [11-Glossary & Project Memory](docs/11-glossary-project-memory.md) — Definitions, locked decisions, and scope limitations.
- [12-Contributor Onboarding Brief](docs/12-contributor-onboarding.md) — Setup checklist and coding guidelines.
- [Novelty and next experiments](docs/research/novelty_and_next_experiments.md) — Literature scan and the prioritised experiment programme that waves 1-4 followed.

> **Note:** PDFs are generated as build artifacts for releases. See [Releases](../../releases) for downloadable PDFs. Some of the numbered documents above pre-date the v2.1 tables; where they disagree with the registry, the registry wins.

## Discussions

| Discussion | Topic | Phase |
|------------|-------|-------|
| [#1](../../discussions/1) | Classical Interpretable Baselines & SHAP Explainability | Phase 1 |
| [#16](../../discussions/16) | Phase 1 Solidification & Baseline Verification | Phase 1 |
| [#4](../../discussions/4) | Deep Learning Baselines, Convolutional Filters & Attribution Maps | Phase 2 |
| [#18](../../discussions/18) | Multi-class Deep Learning & Cross-Cell-Type Generalization | Phase 2 |
| [#5](../../discussions/5) | Pre-trained Foundation Models & Embeddings | Phase 3 |
| [#11](../../discussions/11) | Interpretable CNN Discovers Major Regulatory Switches in Non-Coding DNA | Cross-Phase |
| [#12](../../discussions/12) | Extensibility into Multi-Omics or Cell-Type-Specific Prediction | Phase 4 |

The headline of Discussion #11 was not supported by notebook 10 (see the registry); treat the discussions as historical context.

---

## Quickstart

```bash
git clone https://github.com/PxA-Labs/interpretable-regulatory-genomics.git
cd interpretable-regulatory-genomics
pip install -r requirements.txt
pytest tests/ -v
```

To load a published table: `from datasets import load_dataset; ds = load_dataset("PxALabs/encode-regulatory-elements", "k562_gc_matched")`. Configs and columns are described on the [dataset card](https://huggingface.co/datasets/PxALabs/encode-regulatory-elements). Note that `k562_*` there is genuine K562 data (v2.1); the legacy v1 tables of that name were T-cell elements.

---

## License

MIT License — see [LICENSE](LICENSE). Data and published artefacts carry the licences listed under "Published artefacts".

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.
