# Experiments 54-63 (tiers 4-6): precommitted plans

Status: **research plans, nothing has been run.** Written 2026-12-23. Tracker:
`docs/research/experiment_programme_tracker.md`. Several experiments consume assets the repo
already owns (`irg-conservation-phylop`, repeat coverage, run 24's STARR/CRISPRi lists, run 28's
WGBS accessions, the trained CIM fleet).

## 54. Conservation-conditional evaluation

**Question.** Does any model's composition-controlled signal live in conserved bases?
**Design.** Attach `PxALabs/irg-conservation-phylop` values to test windows (mean phyloP over the
1 kb window and over the top-scoring 200 bp per model). Stratify matched-set AUROC by
conservation tercile; retrain ShallowCNN + CIM on sequence with the top-conservation decile of
bases masked to random bases (composition-preserving replacement). **Rules:** R1: if masked-model
matched AUROC drops by a bootstrap-positive margin, models use conserved signal; if it does not
change, the matched-set signal is composition-adjacent even where conservation is available.
R2 (reported): matched AUROC by conservation tercile per model. **Compute:** ~3 t4-hours, < $2.

## 55. Methylation-conditioned matching

**Question.** Does the residual matched-set signal survive matching on CpG methylation as a third axis?
**Design.** WGBS per run 28's accessions (verify against ENCODE before use); compute per-window mean
methylation for test windows; re-make matched subsets stratifying GC x CpG o/e x methylation
(6x6x6); re-score the published models (saved predictions re-derived as in exp 42/45 protocols)
on the triple-matched subsets. **Rules:** R1: report AUROC deltas double-vs-triple matched per model;
H1 if at least one family keeps >= 90% of its double-matched AUROC on >= 2 of 3 biosamples;
H0 strengthens the circularity claim. **Compute:** ~2 t4-hours, < $1.5.

## 56. Functional validation overlay (STARR/CRISPRi)

**Question.** Which model family best predicts *measured* regulatory activity?
**Design.** Score run 24's K562 STARR-seq significant windows and CRISPRi hit windows with:
tuned XGBoost, ShallowCNN, CIM (all trained on the cCRE benchmark), and AlphaGenome's exp-40
scores restricted to those windows. AUROC/AUPRC of each model's score against the activity labels
(conditional on the run 24 caveat that the first STARR column is an activity measure).
**Rules:** reported with ranks, no H rule (external labels too noisy); the precommitted statement
is the *ordering* and its interval across bootstrap resamples. **Compute:** ~2 t4-hours, < $1.5.

## 57. Attribution stability across seeds

**Question.** How stable are interpretations across seeds for post-hoc vs by-construction methods?
**Design.** For CNN: per-window gradient x input attribution maps on the matched test set, seeds
0/1/2; stability = Spearman correlation of attribution vectors between seeds. For CIM: the exact
per-motif contribution vector is deterministic given weights; stability across seeds of the *top-10
motif list* (overlap). **Rules:** R1: CIM top-10 overlap exceeds CNN attribution-vector median
cross-seed Spearman by a bootstrap-positive margin in >= 2 of 3 biosamples = by-construction
interpretation is more stable; else the stability advantage is not demonstrated. **Compute:** ~2
t4-hours, < $1.5.

## 58. Per-class CIM decomposition (inference only)

**Question.** Do PLS/pELS/dELS windows show class-plausible motif contributions?
**Design.** Inference on the trained CIM fleet (exp 39 models, no retraining): mean named motif
contribution per cCRE class on matched test subsets; check promoter GC-box (SP/KLF) and
AP-1/E-box enrichment patterns by class, and SPI1 by biosample x class. **Rules:** reported with
a permutation null (class-label permutation, 1000 draws) per top motif; no H rule beyond the
null intervals. **Compute:** < 1 t4-hour, < $0.5.

## 59. Planted-motif calibration for CIM's seed anchoring

**Question.** What is the minimum motif signal CIM's R3 interpretation can detect?
**Design.** Plant JASPAR motifs into GC-matched backgrounds at strengths {0.5, 1, 2, 4} and
prevalences {5%, 20%, 50%}; train CIM as in exp 39; measure seed-filter recovery (correlation with
the planted motif) and contribution detection. **Rules:** R1 (reported as a calibration curve with
permutation nulls): the minimum strength-prevalence cell at which recovery beats 95% of the null.
Feeds directly into how strongly exp 39's R3 pass can be interpreted. **Compute:** ~2-3 t4-hours, < $2.

## 60. Small-scale self-supervision test (masked-token pretraining)

**Question.** Does SSL pretraining at small scale help at matched composition, or add composition reliance?
**Design.** Pretrain ShallowCNN's conv trunk with masked-base reconstruction (mask 10% of positions,
cross-entropy) on 100k unlabeled genome windows (train chromosomes only), 3 seeds; then classify
cCRE vs GC-matched negatives as usual. Controls: random-init trunk, and a trunk pretrained on
*shuffled* windows (same k-mer composition). **Rules:** R1: SSL-trunk beats random-init trunk at
matched AUROC with a bootstrap-positive margin in >= 2 of 3 biosamples; R2 (the key control): if
the shuffled-pretrain control recovers most of the gain, the "pretraining" is composition
learning, and the verdict is stated as such. **Compute:** ~5-6 t4-hours, < $3.

## 61. Long-context test (2 kb / 4 kb windows)

**Question.** Does doubling/quadrupling context add anything beyond composition?
**Design.** Extend windows around the same element centres to 2 kb and 4 kb (from the hg38 FASTA -
pin a UCSC download in the job); retrain ShallowCNN, XGBoost 6-mer, CIM at 2 kb; evaluate on the
same matched protocol. **Rules:** R1: matched AUROC improvement at 2 kb vs 1 kb
bootstrap-positive in >= 2 of 3 = context helps; H0 = 1 kb already saturates the task.
R2 (reported): full-minus-matched gap vs window length. **Compute:** ~4-5 t4-hours, < $3.

## 62. Multi-biosample CIM with cell-type terms

**Question.** Does an interpretable model transfer across cell types with plausible motif shifts?
**Design.** CIM trained on all three biosamples jointly, with a learned per-biosample bias and
per-biosample scaling of motif terms; seeds 0/1/2. Evaluate per-biosample matched AUROC vs exp 39's
per-biosample CIM; check the differential motif contributions between biosamples (SPI1 up in
GM12878 is the pre-specified case). **Rules:** R1: joint CIM matches per-biosample CIM within 0.01
matched AUROC in >= 2 of 3 = transfer at no cost; R2: SPI1's GM12878-minus-K562 contribution
difference is positive with a permutation-null interval excluding 0. **Compute:** ~2-3 t4-hours, < $2.

## 63. Hybrid CIM -> XGBoost

**Question.** Do CIM's named motif features add anything to the tuned k-mer baseline?
**Design.** XGBoost on [6-mer features | CIM z-features (128)] vs 6-mer alone, same 24-trial search,
3 biosamples, seeds 0/1/2. **Rules:** R1: hybrid beats 6-mer XGBoost at matched AUROC with a
bootstrap-positive margin in >= 2 of 3 = interpretable features add signal; H0 = k-mers
subsume motif-level features. **Compute:** ~2 t4-hours, < $1.5.
