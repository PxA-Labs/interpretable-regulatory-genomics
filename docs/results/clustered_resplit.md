# Does a homology-clustered split change the picture? (notebook 26, experiment W3.3)

Runs `20261203_irg-26a-cluster-validate` (CPU, Kaggle v4, 4,936 s) and `20261203_irg-26-clustered-resplit` (GPU T4, Kaggle v2, 4,090 s; about 1.2 GPU-hours with the smoke run). The canonical split holds out chromosomes (train chr1-14, X, Y; val chr15-18; test chr19-22) and does not remove paralogous or repeat-derived sequence shared across the split (DATA_CARD known issue 4). Here the same GC-matched v2.1 windows (85,180 T cell, 114,480 K562, 128,845 GM12878) are re-split by clusters of 8-mer similarity, similarity is checked against alignment, and the same models are retrained under both splits. Hypotheses and the rule were fixed in the notebook header before the full runs; two amendments (marked AMENDMENT in the header) were made after the smoke runs and before any result, see "Deviations".

## Method in brief
- Similarity: Jaccard index of the sets of canonical (strand-collapsed) 8-mers of each 1 kb window; exact, all pairs, per biosample. Clusters are connected components of the graph with an edge at Jaccard >= tau; whole clusters go to one split (largest first, to the split with the largest remaining deficit against the chromosome-split sizes). A check asserts that no edge >= tau crosses splits.
- tau: lowest value in {0.10, 0.15, 0.20, 0.30, 0.50} where the largest component is <= 10% of the windows in every biosample and precision against BLAST is >= 0.5. Result: **0.20** (at 0.10 the largest component holds 39-44% of windows; at 0.15, 7.5-12%).
- Models retrained from scratch under both splits with identical code: 6-mer XGBoost (notebook-11 configuration, learning rate 0.1, cap 1,000 trees), ShallowCNN (3 seeds each) and AttnCNN (1 seed), at most 20 epochs. Ensemble AUROC on the full test set; 95% intervals from a bootstrap over clusters (500 replicates, the two test sets resampled independently).

## 1. Is 8-mer Jaccard a usable homology proxy? Partly: precise, very insensitive (H2 fails)
Validation sample: 4,000 random GM12878 windows (7,998,000 pairs). Tools actually run: BLAST+ 2.12.0 `blastn` (primary), minimap2 via mappy 2.31, Biopython 1.88 Smith-Waterman (60 pairs per Jaccard bin). "Supported" = local alignment >= 100 bp at >= 70% identity (BLAST e-value <= 1e-5).

| Jaccard bin | pairs (see note) | BLAST-supported | Smith-Waterman (60 pairs) | minimap2-supported |
|:--|--:|--:|--:|--:|
| [0, 0.05) | 1,415 (random sample) | 1.6% | 1/60 | 0 |
| [0.05, 0.10) | 414,352 | 55% | 32/60 | 0 |
| [0.10, 0.15) | 16,517 | 95% | 57/60 | 0 |
| [0.15, 0.20) | 1,179 | 100% | 60/60 | 0 |
| [0.20, 0.30) | 406 | 100% | 60/60 | 0 |
| [0.30, 0.50) | 259 | 100% | 60/60 | 0 |
| >= 0.50 | 34 | 100% | 34/34 | 9% |

Note: pairs with Jaccard >= 0.05 are all enumerated; the first row is a random sample of pairs below 0.05, so its count is not the population count. Random window pairs have median Jaccard 0.025 (99.9th percentile 0.115).

At the chosen tau = 0.20: precision 1.00 (all 699 pairs with Jaccard >= 0.20 in the sample are BLAST-supported) but recall 0.17% (of 420,900 BLAST-supported pairs, about 5.3% of all pairs, only 0.17% have Jaccard >= 0.20). **H2 (precision and recall both >= 50%) is not met.** Jaccard >= 0.20 finds close homologs and overlapping windows; it misses nearly all alignable pairs, most of which sit at Jaccard 0.05-0.10, in the band where a bin is only 55% alignable and the compositional background starts. What drives those pairs was not tested here; shared repeat-derived sequence is the likely candidate but this notebook did not check it against a repeat annotation. minimap2 found almost no pairs (3 supported), consistent with its filter against highly repetitive minimizers, so it is not a usable reference for this question; BLAST and Smith-Waterman agree within sampling noise in every bin.

Consequence: a cluster split at tau = 0.20 removes close paralogs and neighbours, not pervasive shared repeat sequence. A split that removed all alignable pairs would have to put most windows in one component.

## 2. Leakage actually removed by the cluster split is small
Fraction of test windows with a train window at Jaccard >= tau (from `cluster_stats.csv`):

| | tau >= 0.20 chromosome split | tau >= 0.20 cluster split | >= 0.10 chromosome | >= 0.10 cluster |
|:--|--:|--:|--:|--:|
| T cell | 4.0% | 0 | 28.6% | 26.0% |
| K562 | 4.6% | 0 | 32.6% | 30.6% |
| GM12878 | 4.2% | 0 | 32.2% | 30.5% |

Only 4-5% of chromosome-split test windows have a train neighbour at the clustering threshold, and at 0.10 the cluster split is barely different (26-31% vs 29-33%).

## 3. Precommitted comparison (full test set, ensemble AUROC)

| biosample | model | chromosome split | cluster split | gap (chr - cluster) [95% CI] |
|:--|:--|--:|--:|:--|
| T cell | XGBoost 6-mer | 0.892 | 0.839 | +0.053 [+0.041, +0.066] |
| T cell | ShallowCNN | 0.885 | 0.833 | +0.052 [+0.040, +0.066] |
| T cell | AttnCNN (1 seed) | 0.879 | 0.834 | +0.045 [+0.032, +0.058] |
| K562 | XGBoost 6-mer | 0.872 | 0.818 | +0.054 [+0.039, +0.068] |
| K562 | ShallowCNN | 0.866 | 0.815 | +0.050 [+0.037, +0.066] |
| K562 | AttnCNN (1 seed) | 0.861 | 0.791 | +0.070 [+0.055, +0.084] |
| GM12878 | XGBoost 6-mer | 0.845 | 0.802 | +0.043 [+0.032, +0.054] |
| GM12878 | ShallowCNN | 0.845 | 0.808 | +0.037 [+0.025, +0.049] (lower bound 0.0248 in gaps.csv) |
| GM12878 | AttnCNN (1 seed) | 0.848 | 0.801 | +0.046 [+0.035, +0.058] |

**Literal outcome of the precommitted rule: H1** (gap > 0.01 with the lower bound > 0 for both XGBoost and ShallowCNN in 3 of 3 biosamples; 0 of 3 satisfy H0). Sanity check: the chromosome-split XGBoost numbers (0.892, 0.872, 0.845) match the notebook-11 seed-0 full-test values quoted in `longk_xgb.md` (0.892, 0.872, 0.845), so the retraining pipeline reproduces the earlier one despite the smaller budget.

## 4. Why the literal H1 should not be read as "the chromosome split was leaky"
The gap is real as a difference between two test populations; the evidence that it is caused by homology leakage is weak, and several things point the other way.

1. **The cluster-split test set is a different population.** Positive rate is 0.28 / 0.23 / 0.26 (T cell / K562 / GM12878) in the cluster test sets against 0.50 in the chromosome test sets, and 0.59-0.61 in the cluster training sets. Positives fall in multi-window clusters (largest-first placement sends big clusters to train) while the GC-matched negatives are mostly singletons, so cluster membership is correlated with the label. Only 0-3% of cluster-test windows are in a non-singleton cluster against 54-59% for the chromosome test. Test GC is lower (0.50-0.55 vs 0.57-0.60) and repeat fraction higher (0.28-0.36 vs 0.24-0.31). AUROC does not depend on prevalence, but the composition changed with it.
2. **The windows that do share neighbours are not easier.** Chromosome-split AUROC by maximum Jaccard to any train window (floor 0.1; bin edges below 0.1 are empty): no neighbour >= 0.1 gives T cell 0.903 / K562 0.878 / GM12878 0.853 (XGBoost); neighbour at 0.10-0.20 gives 0.850 / 0.841 / 0.801; >= 0.20 gives 0.876 / 0.901 / 0.817. Windows with train neighbours at 0.10-0.20 score lower, and those at >= 0.20 are mixed (higher than the 0.10-0.20 group in all three, higher than the no-neighbour group only in K562); this is not the monotone rise that leakage inflation would predict. These groups also differ in composition, so this is not a clean causal test either.
3. **Magnitude.** Only 4-5% of chromosome-test windows have a neighbour at >= 0.2 (section 2); removing the benefit on those windows cannot by itself produce a 0.04-0.05 AUROC change.
4. **GC+CpG matching shrinks the gap.** On the GC+CpG-matched test subsets (computed within each split; no intervals) the XGBoost gap is T cell 0.747 vs 0.732 (+0.015), K562 0.772 vs 0.729 (+0.043), GM12878 0.756 vs 0.746 (+0.010); ShallowCNN +0.026, +0.055, +0.018. This is consistent with composition contributing, not proof of it.

What can be said: the chromosome split's headline AUROCs are about 0.04-0.05 higher than on a test set built from cluster-disjoint, mostly singleton windows with a different label mix. Whether that is homology, composition, or label-cluster correlation is not separated by this design. A label-stratified cluster assignment (equal positive rate per split) is the obvious next control and was not run.

## 5. Is the model ordering preserved? (CNN minus XGBoost, full test set, ensemble)
| biosample | model | chromosome split | cluster split |
|:--|:--|:--|:--|
| T cell | ShallowCNN | -0.007 [-0.012, -0.003] | -0.007 [-0.012, -0.002] |
| T cell | AttnCNN | -0.013 [-0.018, -0.008] | -0.005 [-0.010, +0.001] |
| K562 | ShallowCNN | -0.006 [-0.010, -0.002] | -0.002 [-0.008, +0.003] |
| K562 | AttnCNN | -0.011 [-0.016, -0.006] | -0.027 [-0.033, -0.021] |
| GM12878 | ShallowCNN | -0.000 [-0.005, +0.004] | +0.006 [+0.001, +0.011] |
| GM12878 | AttnCNN | +0.003 [-0.002, +0.008] | -0.001 [-0.006, +0.005] |

XGBoost is level with or ahead of both CNNs in nearly every cell under both splits, including GM12878 where notebook 13 found a CNN edge on the GC+CpG-matched set. Here that edge is not visible on the full test set; the only positive interval is ShallowCNN on the GM12878 cluster split (+0.006). On the matched subsets (no intervals) GM12878 AttnCNN leads XGBoost by 0.010 (chromosome) and 0.004 (cluster). These retrained CNNs are under-trained (see limitations), so this table says nothing against notebook 13; it only shows the ordering is not obviously split-dependent.

## 6. Calibration per GC decile (descriptive)
Deciles are of test-window GC within each split; ensemble probabilities; per-decile values in `calibration_gc_decile.csv` (full and GC+CpG-matched sets).
- **Chromosome split, full test set (balanced labels):** overall mean prediction is close to the positive rate (ECE 0.02-0.05 for XGBoost and ShallowCNN; AttnCNN 0.05-0.16, GM12878 AttnCNN under-predicts at mean 0.34). Across GC deciles the error is systematic: the highest-GC decile is over-predicted for XGBoost and ShallowCNN in all three biosamples (mean prediction minus positive rate +0.03 to +0.12) and middle deciles (3-4) are under-predicted (down to about -0.11). On the matched subsets the same pattern is stronger (decile 10 over-predicted by +0.09 to +0.19; decile 3-4 under-predicted by -0.07 to -0.17 across XGBoost and ShallowCNN).
- **Cluster split, full test set:** for XGBoost and ShallowCNN every decile is over-predicted by +0.09 to +0.34 because the models were trained at a positive rate of about 0.6 and tested at about 0.25. This is prior shift from the split design, not a GC effect, and should not be read as a model property. On the balanced matched subsets mean prediction is +0.02 to +0.13 above 0.50 (decile 1: +0.05 to +0.08 for XGBoost and +0.19 to +0.23 for ShallowCNN).
- So calibration is not stable across GC, and the cluster split is not a fair calibration test unless prevalence is matched. No recalibration was attempted.

## Deviations from the original design (all recorded in the notebook headers before any result)
1. **tau grid.** The first design used {0.03, 0.05, 0.10, 0.20}. The 26a smoke run showed random window pairs already sit at Jaccard 0.02-0.03, so 0.03 is background, and the first full attempt of 26a (v1) died before producing output (cause unconfirmed; probably memory). The grid became {0.10 ... 0.50} with a common tau and a BLAST-precision condition. This was decided from smoke data on background similarity, before any model result.
2. **BLAST as primary alignment tool**, because minimap2 returned almost nothing (see section 1). Smith-Waterman kept as a third check.
   Amendment note (2026-12-03): the original precommitted H2 defined recall against minimap2-defined pairs. The 26a amendment, written before any full 26a or model result, made BLAST the reference, because minimap2 drops repetitive minimizers. This is a post-hoc change of the reference tool relative to the original precommitment; the H2 verdict reported here uses BLAST as the reference. The original precommitted text in the notebook header is unchanged.
3. **Training budget.** Cap 1,000 trees and 20 epochs instead of 1,500 and 30, to stay under the 2 GPU-hour ceiling after the tables turned out to hold 85k-129k windows, not about 50k. Same in both splits.

## Limitations
- **Under-training.** All 18 ShallowCNN runs and 5 of 6 AttnCNN runs hit the 20-epoch cap, and 5 of 18 XGBoost runs hit the tree cap. Absolute AUROCs are therefore not comparable with notebooks 07 and 13; the within-split contrasts are.
- The two test sets contain different windows, so the gap is unpaired; the cluster bootstrap covers test-sampling noise only, not training-seed variance (3 seeds; AttnCNN 1 seed).
- One clustering rule (single linkage at tau = 0.20, largest-first assignment). Other rules (label-stratified assignment, lower tau with repeat masking) were not run; they could change both the test composition and the gap.
- The similarity validation uses one biosample (GM12878), one random sample, and a fixed "supported" definition (>= 100 bp, >= 70% identity); BLAST used default DUST masking.
- Windows in the cluster split that fall below tau still share alignable sequence with train (section 1), so this split is not homology-free.

## Files
Run records: `experiments/runs/20261203_irg-26a-cluster-validate/`, `experiments/runs/20261203_irg-26-clustered-resplit/` (`auroc.csv`, `gaps.csv`, `dose_response.csv`, `calibration_gc_decile.csv`, `test_composition.csv`, `raw_models.csv`, `protocol.json`; validation and cluster tables in the 26a record). Per-window cluster assignments, predictions and model weights are in the Kaggle kernel outputs. Kernel `irg-26b-push-clustered-resplit-to-hf` was run by the user on 2026-12-03 and completed on Kaggle; files landed and were listed on Hugging Face in `PxALabs/irg-clustered-resplit-models` and `PxALabs/irg-cluster-assignments` (private). Contents were not otherwise verified here. An earlier auto-run of this kernel on Kaggle, without the HF_TOKEN secret attached, errored as expected; no token was used.
