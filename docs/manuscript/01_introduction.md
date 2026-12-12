# 1. Introduction (draft)

> Draft status: see `README.md`. `[CITE: ...]` = citation still to be added and verified against the primary source.

Candidate cis-regulatory elements (cCREs) mark the non-coding sequences that control when and where genes are active, and cataloguing them
across cell types is a central output of large consortium projects [Moore2020; ENCODE2012]. A long line of work asks whether the DNA
sequence alone predicts such elements, first with k-mer and motif features and then with convolutional and attention-based neural networks
[Alipanahi2015; Zhou2015; Kelley2016] and, more recently,
with large pretrained genomic language models [Ji2021; Zhou2023; DallaTorre2025; Nguyen2023]. Because
these models are opaque, interpretation is usually added after the fact: first-layer convolutional filters are converted to position weight
matrices and compared with transcription-factor motif databases [Gupta2007; Rauluseviciute2024], and per-feature attributions are computed
[Lundberg2017; Lundberg2020].

Four practical problems make reported results in this area hard to interpret.

**(i) The task depends on how negatives are built.** Random genomic windows differ from cCREs in simple composition (GC and CpG content), so a
classifier can score well from composition alone. We state this as our own observation rather than citing prior work. In our data, random negatives inflate AUROC by 0.07-0.09 relative to
GC-matched negatives, and two composition features alone separate promoter-like elements from GC-matched background at AUROC 0.88-0.90
(`docs/results/phase1_unified_baselines.md`, `docs/results/multiclass_shap.md`).

**(ii) Comparisons depend on how much tuning each side receives.** A neural network is usually compared with an untuned classical model. We find that giving
gradient-boosted trees on k-mer frequencies a modest hyperparameter search removes most of the advantage a tuned CNN appeared to have
(`docs/results/cnn_tuned.md`, `docs/results/xgb_tuned.md`). The reverse also holds: when the CNN receives an architecture search of comparable size, a
matched-test gap in its favour of about 0.04-0.05 AUROC appears (`docs/results/tuning_budget.md`, `docs/results/tuning_budget_replication.md`). Which model
"wins" is therefore a statement about the tuning protocol as much as about the model family.

**(iii) Interpretation claims are rarely tested against a null.** Filter-to-motif matches are commonly reported at permissive thresholds without
correction for the many motifs searched. When we control the false discovery rate against a shuffled-motif null, only 0.4% of 3,699 first-layer
filters resemble a known motif (`docs/results/motif_fdr.md`).

**(iv) The evaluation split can flatter a model.** A chromosome hold-out can overstate generalisation if related sequence sits on both sides. We test this with
sequence-similarity clusters, and find that roughly half to two thirds of the apparent drop under a cluster split disappears once the test population is matched, leaving a smaller residual we cannot attribute
(`docs/results/clustered_resplit.md`, `docs/results/cluster_control_w33.md`).

We therefore treat this as an evaluation problem rather than a modelling one. **Our contribution is a controlled, reproducible evaluation
protocol and the negative and nuanced results it produces**, not a new model. Specifically we (1) build confound-aware benchmark tables for three
biosamples with chromosome-level splits, near-duplicate flags and three negative strategies; (2) evaluate classical and convolutional models under GC-, CpG- and repeat-matched test sets (frozen pretrained DNA language models are examined separately, in an extension reported in Section 3.12);
(3) compare the classical baseline and the CNN under matched hyperparameter-search budgets and report the outcome both ways; (4) test interpretability claims with an
explicit null and FDR control, calibrated with planted motifs; (5) test the evaluation split with homology clusters and a label-stratified control; and (6) publish every
run, with logs, code versions and artefacts, so that each number can be reproduced. Each experiment has its decision rule written before the run, and results that
contradict our earlier statements are reported as such.

Research questions (each is answered by a results document):

- **RQ1.** How much of the apparent discrimination of cCREs from GC-matched background is explained by GC, CpG and repeat content?
  (`cpg_ablation.md`, `repeat_control.md`)
- **RQ2.** Does a CNN outperform a tuned k-mer baseline once composition is controlled? (`cnn_tuned.md`, `xgb_tuned.md`)
- **RQ3.** Is cross-cell-type transfer inflated by elements shared between cell types, and by class composition? (`transfer_by_class.md`)
- **RQ4.** What sequence features separate promoter-like, proximal and distal enhancer-like elements once composition is controlled?
  (`multiclass_shap.md`)
- **RQ5.** Do first-layer CNN filters correspond to known transcription-factor motifs at a controlled false discovery rate? (`motif_fdr.md`, `planted_motif_w13.md`)
- **RQ6.** Does a CNN edge over a k-mer baseline survive equal tuning budgets and more training data, and what does it depend on? (`xgb_wide.md`,
  `wave1_uncertainty.md`, `shuffle_ladder.md`, `longk_xgb.md`, `tuning_budget.md`, `tuning_budget_replication.md`, `learning_curves.md`, `learning_curves_replication.md`)
- **RQ7.** Are the negatives clean, and do models track biosample specificity or shortcut reliance beyond composition? (`wave1_uncertainty.md`, `specificity_w21.md`,
  `shortcut_reliance_w22.md`)
- **RQ8.** How much of the drop under a homology-cluster split is leakage, and how much is a change in the test population? (`clustered_resplit.md`,
  `cluster_control_w33.md`)
- **RQ9.** Does training-time debiasing against composition help, and do the scores relate to function, conservation and methylation? (`debiasing.md`,
  `k562_functional.md`, `conservation.md`, `cpg_bio_followup.md`)
- **RQ10.** Do frozen embeddings of pretrained DNA language models add information about cCRE status beyond tuned 6-mer features once GC and CpG composition is
  matched? (Section 3.12; `docs/research/lm_mixture_plan.md`)
- **RQ11.** Does a stack of experts that includes language-model experts beat the best stack without them under the same conditions? (Section 3.12)

## 1.1 Related work

**Sequence models of regulatory elements.** Gapped k-mer features and SVMs were introduced because ordinary long k-mers become sparse as k grows [Ghandi2014], and CNNs and
attention models later became the common choice [Alipanahi2015; Zhou2015; Kelley2016]. Pretrained genomic language models are a further step [Ji2021; Zhou2023; DallaTorre2025;
Nguyen2023]. A recent evaluation across six regulatory genomics tasks reports that probing current genomic language-model representations gives no substantial advantage over
conventional methods on one-hot sequence, and that highly tuned supervised models trained from scratch can match or beat them [Tang2025]. That finding concerns language models, a
different comparison from ours, but it points the same way as ours on tuning: conclusions about model families depend on the strength of the baselines. Large expression-prediction
models have been reported to capture promoter determinants but to largely miss distal enhancer effects [Karollus2023]; our classification setting differs, and we draw no mechanistic
conclusion from the similar ordering of promoter-like and distal enhancer-like classes.

**Evaluation pitfalls.** The structure of genomics data can bias performance evaluations, and supervised machine learning in genomics has several common pitfalls [Whalen2022]. More
generally, many failures of deep learning have been described as symptoms of shortcut learning [Geirhos2020]. Curated benchmark collections for regulatory-element classification
exist [Gresova2023]. Our contribution is not a new benchmark or model; it is a set of controls (composition matching, matched tuning budgets, interpretation nulls, homology-aware and
population-matched splits) applied together to one ENCODE-derived task, with every decision rule fixed beforehand.

**Interpretation.** First-layer filters are commonly compared with motif databases using a similarity score such as Tomtom [Gupta2007; Rauluseviciute2024]. Synthetic-sequence experiments
show that whether first-layer filters represent whole motifs or partial motifs depends on architecture, in particular filter size and max-pooling [Koo2019]. This is a possible reason for
the low motif-match yield we observe, which we did not test.

**Scope.** Pretrained language models enter only through the frozen-embedding extension of Section 3.12 (RQ10 and RQ11), which uses three models and does not cover fine-tuning. [TODO for authors: confirm that this related-work section is complete for the venue; other relevant literature
(for example on GC bias in regulatory-sequence benchmarks and on homology-aware splitting) was not located and verified, and is therefore not cited.]
