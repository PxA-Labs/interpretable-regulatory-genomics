# Does the chromosome-to-cluster AUROC drop survive a label-stratified cluster split? (notebook 31, experiment W3.3 control)

Run `20261205_irg-31-cluster-control` (Kaggle kernel `purvanshj009/irg-31-cluster-control` v2, full run, GPU T4, 2,059 s by the kernel's own timer, about 0.57 GPU-hours; start-up and queue time are not measured). Source files: `experiments/runs/20261205_irg-31-cluster-control/results/` (`auroc.csv`, `gaps.csv`, `stratified_split_sizes.csv`, `test_composition.csv`, `raw_models.csv`, `protocol.json`) and the log. Hypotheses and the decision rule were committed in the notebook header before the run (commit b4a5616); no amendment was needed.

## Question
Notebook 26 (`clustered_resplit.md`) found that chromosome-split AUROC exceeds cluster-split AUROC by 0.037-0.070, but the cluster test sets had a positive rate of 0.23-0.28 against 0.50, and the cluster training sets 0.59-0.61. Positives fall in multi-window clusters and negatives are mostly singletons, so the earlier split changed the label/cluster-size mix, not only the prevalence. The gap could not be attributed to leakage. Here the same clusters are re-assigned so that every split has the chromosome split's size and positive rate, and the same models are retrained.

## Design
- Clusters: connected components at 8-mer Jaccard >= 0.2 (kernel 26a assignments); whole clusters go to one split; asserted in code that no cluster id crosses splits.
- Stratified assignment, deterministic (seed 0), per biosample: targets are the chromosome-split size and positive count of each split. Greedy placement of clusters in descending size, each into the split minimising a squared size-and-positive-count deficit J, then up to 200,000 local-search moves or swaps accepted only if J falls. Precommitted tolerance: positive rate within 0.005 of 0.500 and size within 2% of the target in every split.
- Retraining: from scratch on the stratified split with the notebook-26 code and budget (XGBoost 6-mer, 3 seeds; ShallowCNN, 3 seeds; AttnCNN, 1 seed; at most 20 epochs, cap 1,000 trees). The chromosome and unstratified-cluster results are not retrained; their per-window ensemble predictions come from the kernel-26 output.
- Metric: ensemble AUROC on the full test set (primary) and on the GC/CpG-matched subset. Gaps with 95% percentile intervals from a cluster bootstrap, 500 replicates. **Declared deviation (in the header):** the three test sets contain different windows, so there is no window-level pairing; they are resampled independently by cluster. The interval covers test-sampling noise only, not training-seed variance.

Resulting splits (`stratified_split_sizes.csv`; tolerance met in all nine splits, cost J = 0, i.e. exact match to the chromosome sizes and positive counts):

| biosample | train / val / test windows | positive rate train / val / test, stratified | same, earlier unstratified cluster split |
|:--|:--|:--|:--|
| T cell | 59,568 / 13,190 / 12,422 | 0.500 / 0.500 / 0.500 | 0.593 / 0.289 / 0.277 |
| K562 | 81,079 / 17,538 / 15,863 | 0.500 / 0.500 / 0.500 | 0.608 / 0.243 / 0.230 |
| GM12878 | 91,717 / 20,528 / 16,600 | 0.500 / 0.500 / 0.500 | 0.600 / 0.251 / 0.257 |

## Results: chromosome-split minus stratified-cluster AUROC (full test set; the precommitted quantity)
Ensemble AUROC (`auroc.csv`); gap with 95% cluster-bootstrap interval (`gaps.csv`, kind `chromosome_minus_stratified`). "Meets" = gap >= 0.02 and lower bound > 0.

| biosample | model | chromosome | stratified cluster | gap [95% CI] | meets |
|:--|:--|--:|--:|:--|:--|
| T cell | XGBoost 6-mer | 0.892 | 0.864 | +0.0284 [+0.0163, +0.0423] | yes |
| T cell | ShallowCNN | 0.885 | 0.857 | +0.0278 [+0.0139, +0.0420] | yes |
| T cell | AttnCNN (1 seed, not in rule) | 0.879 | 0.848 | +0.0314 [+0.0180, +0.0454] | (yes) |
| K562 | XGBoost 6-mer | 0.872 | 0.851 | +0.0203 [+0.0069, +0.0352] | yes (by 0.0003) |
| K562 | ShallowCNN | 0.866 | 0.846 | +0.0193 [+0.0051, +0.0340] | **no** (0.0193 < 0.02) |
| K562 | AttnCNN (1 seed, not in rule) | 0.861 | 0.828 | +0.0331 [+0.0186, +0.0481] | (yes) |
| GM12878 | XGBoost 6-mer | 0.845 | 0.829 | +0.0156 [+0.0033, +0.0270] | no |
| GM12878 | ShallowCNN | 0.845 | 0.828 | +0.0172 [+0.0039, +0.0291] | no |
| GM12878 | AttnCNN (1 seed, not in rule) | 0.848 | 0.824 | +0.0239 [+0.0121, +0.0359] | (yes) |

## Verdict: H0 (precommitted rule, applied literally)
H1 required, for BOTH XGBoost and ShallowCNN, a gap >= 0.02 with lower bound > 0 in at least 2 of 3 biosamples. XGBoost meets it in 2 of 3 (T cell, K562); ShallowCNN meets it in 1 of 3 (T cell). The rule therefore returns **H0** (`protocol.json`: verdict H0, `h1_counts_full` xgb_k6 2, shallow_cnn 1). The result is close to the boundary and should be read that way: the ShallowCNN K562 gap is 0.0193, 0.0007 below the threshold, and the XGBoost K562 gap clears it by 0.0003. All six XGBoost/ShallowCNN gaps are positive with intervals excluding zero (+0.016 to +0.028); they are simply below the 0.02 materiality threshold in three of six cells. The 0.02 threshold was our choice, not a statistical one, so "H0" here means "the rule's bar was not met", not "no gap". The matched-set rule (no verdict weight) gives XGBoost 0 of 3 and ShallowCNN 1 of 3 (K562).

## Comparison with the earlier unstratified cluster split
Gap chromosome minus unstratified cluster (`chromosome_minus_unstratified_cluster`), and the stratified-minus-unstratified AUROC difference (`stratified_minus_unstratified_cluster`), full test set:

| biosample | model | chr - unstratified [CI] | chr - stratified [CI] (above) | stratified - unstratified [CI] |
|:--|:--|:--|:--|:--|
| T cell | XGBoost | +0.0529 [+0.0385, +0.0661] | +0.0284 | +0.0245 [+0.0142, +0.0341] |
| T cell | ShallowCNN | +0.0524 [+0.0379, +0.0665] | +0.0278 | +0.0246 [+0.0135, +0.0349] |
| K562 | XGBoost | +0.0539 [+0.0392, +0.0692] | +0.0203 | +0.0336 [+0.0238, +0.0434] |
| K562 | ShallowCNN | +0.0504 [+0.0353, +0.0659] | +0.0193 | +0.0311 [+0.0212, +0.0414] |
| GM12878 | XGBoost | +0.0428 [+0.0300, +0.0562] | +0.0156 | +0.0272 [+0.0178, +0.0376] |
| GM12878 | ShallowCNN | +0.0368 [+0.0246, +0.0498] | +0.0172 | +0.0197 [+0.0102, +0.0301] |

Stratifying raises cluster-split AUROC for every model and biosample (all full-set intervals exclude zero, including AttnCNN). Computed from the gaps above, the stratified gap is 36-54% of the unstratified gap for XGBoost and ShallowCNN: roughly half to two thirds of the earlier drop disappears when size and positive count are matched, and a residual of 0.016-0.028 remains. The unstratified numbers reproduce notebook 26 (for example K562 XGBoost cluster AUROC 0.818, GM12878 ShallowCNN gap 0.0368).

GC/CpG-matched test subsets (`gaps.csv`, set `gc_cpg_matched`, kind `chromosome_minus_stratified`; no verdict weight): XGBoost T cell +0.017 [-0.011, +0.043], K562 +0.022 [-0.002, +0.047], GM12878 -0.004 [-0.025, +0.014]; ShallowCNN +0.025 [-0.003, +0.054], +0.036 [+0.013, +0.064], +0.009 [-0.013, +0.031]. Of these six XGBoost and ShallowCNN cells, only ShallowCNN K562 has a lower bound above zero. These matched sets have 6,514-12,068 windows and are balanced within bins, but they are different windows in each split and the intervals are wide.

Model ordering within the stratified split (CNN minus XGBoost, full test set): ShallowCNN T cell -0.0064 [-0.0107, -0.0025], K562 -0.0047 [-0.0082, -0.0008], GM12878 -0.0017 [-0.0063, +0.0033]; AttnCNN -0.0159, -0.0237, -0.0057 (all intervals below zero). XGBoost is level or ahead, as in notebook 26.

## What the outcome does and does not show
- It shows that most of the earlier 0.04-0.07 chromosome-minus-cluster gap does not survive once the cluster split has the chromosome split's size and positive count in each split; quoting the notebook-26 gap as an estimate of leakage would be wrong. This is the outcome the header pre-stated for H0.
- It does not show that the chromosome split is leakage-free. A positive residual (+0.016 to +0.028, intervals above zero for all six XGBoost/ShallowCNN cells) remains, which is under the 0.02 bar in three of six cells; the bar was ours. That residual is consistent with some homology leakage, and equally consistent with any other population difference (the pre-stated reading for H1 applies to it as well).
- It does not make the two test sets the same population. Section "Composition" below shows they still differ in cluster-size mix.

## Composition of the stratified test sets (`test_composition.csv`, `auroc.csv`)
- Share of test windows in non-singleton clusters: stratified 0.170 / 0.211 / 0.200 (T cell / K562 / GM12878) against 0.568 / 0.589 / 0.540 for the chromosome test set and 0.027 / 0 / 0 for the earlier unstratified cluster test set. Largest cluster share of the test set is 0.07-0.13% (the header's worst-case concern of a 10-20% cluster did not occur).
- Label and cluster size remain correlated in the stratified test sets: windows in non-singleton clusters are almost all positive (T cell 2,110 of 2,112; K562 3,339 of 3,347; GM12878 3,326 of 3,328), while singleton windows are 40% / 37% / 37% positive (4,101 of 10,310; 4,593 of 12,516; 4,974 of 13,272). So positive rate is matched, the label/cluster-size mix is only partly restored.
- Mean GC of the stratified test sets is 0.557 / 0.534 / 0.504 against 0.604 / 0.588 / 0.566 for chromosome tests; mean repeat fraction 0.253 / 0.310 / 0.329 against 0.238 / 0.281 / 0.308. These composition shifts are of the kind the earlier note associated with part of the gap; they were not adjusted for here beyond the matched subset.
- Singleton versus non-singleton AUROC in the stratified test sets (descriptive, ensemble, XGBoost): T cell 0.826 vs 0.989, K562 0.812 vs 0.831, GM12878 0.799 vs 0.737. The T cell non-singleton value rests on 2 negatives and is not interpretable. There is no consistent direction across biosamples.

## Limitations
- Absolute AUROCs reflect the notebook-26 budget: all nine ShallowCNN runs and two of three AttnCNN runs hit the 20-epoch cap, and all three GM12878 XGBoost runs are flagged as hitting the 1,000-tree cap (`raw_models.csv`). Within-split contrasts are comparable; absolute values are not comparable with notebooks 07 and 13.
- Unpaired test sets; the bootstrap covers test-sampling noise only, not training-seed variance (3 seeds; AttnCNN 1 seed), and only one stratified assignment (seed 0, one clustering rule, tau 0.2) was drawn. A different feasible assignment would give a different test set; the spread across assignments was not measured.
- The tau = 0.20 clusters remove close paralogs and overlapping windows, not pervasive alignable repeat sequence (`clustered_resplit.md`, section 1); the stratified split is not homology-free.
- Test sets still differ in cluster-size mix, GC and repeat content (above), so the residual gap cannot be assigned to a cause by this design.
- The threshold 0.02 and the "2 of 3 biosamples for both models" rule are conventions we set; two cells sit within 0.001 of the threshold, so the verdict is sensitive to it.
- Only the small result tables and log are committed. Per-window predictions, stratified assignments and model weights are in the Kaggle kernel output; kernel `irg-31b-push-cluster-control-to-hf` pushed 33 files (21 models, 12 result files, prefixed `control_`) to the public repo `PxALabs/irg-clustered-resplit-models` on 2026-12-05. Read-back of the file list was checked; hashes were not compared against the Kaggle outputs; `MANIFEST.sha256` was extended afterwards using the Hub's own SHA-256 metadata and small-file downloads.


## Correction (2026-12-24, experiment 44)

Experiment 44 (`docs/results/exp44_cluster_redraws.md`, run
`experiments/runs/20261224_irg-44-cluster-redraws/`) redrew the cluster assignment five
times per biosample (randomised greedy tie-breaks, taus 0.15/0.20/0.30, both models
retrained per draw) and found the residual gap of this run is an assignment artefact:
zero of 15 draws anywhere have a CI excluding 0, and the sign flips across draws
(means -0.005 to -0.023 vs this run's +0.016 to +0.028). The mechanism is documented in
`PxALabs/irg-cim-runs/exp44_tcell_repro31.json`: the stratification matches only size
and positive count, leaving the label-cluster-size mix free - greedy families that pack
the test split with non-singletons make it easy (AUROC 0.905), singleton-heavy families
make it hard (0.864), reproducing the original +0.028. This run's specific assignment
could not be reproduced exactly (its J normalisation is undocumented). The claim above
therefore holds "under the original assignment" only, as this run's own limitations
section anticipated.
