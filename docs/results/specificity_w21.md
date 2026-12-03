# Specificity under composition control (W2.1, notebook 19)

Run `20261203_irg-19-specificity` (Kaggle `purvanshj009/irg-19-specificity`, version 3, GPU T4, 2,135 s in-notebook). Protocol, definitions, the two precommitted predictions and the decision rule are in the notebook header (`kaggle/kernels/19-specificity/19_specificity.py`), written before any run; **Amendment 1** in the same header (written after smoke v1, before the full run, using only membership counts, no model result) changed two things and is described under "Deviations". Full tables: `experiments/runs/20261203_irg-19-specificity/results/`.

## What was asked
Within a fixed class (dELS first, then PLS and pELS), can sequence separate biosample-specific cCREs from cCREs active in all three biosamples (T cell, K562, GM12878) beyond composition (GC, CpG obs/exp, repeat fraction)? And does a pairwise "which biosample" task follow lineage distance? Definitions (all within one class and biosample):

- **D1** (primary): positive = only in X (accession absent from both other biosample tables, and no different-accession cCRE of another biosample whose window overlaps by at least 50%); negative = in all 3.
- **D2**: positive = absent from at least one other biosample, nothing ambiguous; negative = in all 3. **D3**: positive = only in X; negative = in X and at least one other. **D4**: D1 with the stricter any-bp adjacency rule.
- **PAIR**: only-in-A vs only-in-B elements of one class.

Counts (`membership_counts.csv`): 3,238 elements are in all three biosamples (same number in each table, a consistency check). All-3 dELS: **229 (T cell), 267 (K562), 267 (GM12878)** (class is the label in that biosample's table, so it can differ between tables). Only-in-X dELS: 5,196 / 12,571 / 19,311 under the 50% rule. The any-bp adjacency rule would have excluded 57-74% of all elements (see Deviations).

Evaluation: out-of-fold over all chromosomes (5 chromosome folds; fold 0 = chr19-22; early stopping on the next fold; no downsampling before splitting; class-weighted training). Evaluation sets: `full` (natural base rate), `gc_cpg_matched` (8x8 quantile cells, base rate 0.5), `gc_cpg_rep_matched` (adds 6 repeat bins). Models: composition-only logistic regression (GC, CpG obs/exp, repeat fraction; "comp3"), XGBoost on 6-mer frequencies (3 seeds for D1/PAIR, 1 for D2-D4), ShallowCNN trained on the task (dELS D1/PAIR only; 2 seeds), and the saved notebook-07/11 cCRE models applied zero-shot (chr19-22 only, since they were trained on the other chromosomes). Intervals are 95% chromosome-cluster bootstraps (200 replicates, about 23 chromosomes); they cover chromosome-sampling noise, not training-seed or data-selection variance. No task was skipped (`skipped.csv` is empty; the wall-clock guard was not reached).

## Prediction (a): specificity beats composition (dELS, D1, matched) - FALSIFIED
Rule: XGBoost-6-mer AUPRC minus composition-only AUPRC of at least 0.03 with chromosome-CI lower bound above 0, in at least 2 of 3 biosamples. Observed 0 of 3. Matched sets, base rate 0.5:

| biosample | n pos = n neg | comp3 AUROC / AUPRC | XGB-6mer AUROC / AUPRC | XGB - comp3 AUPRC [chrom 95% CI] | ShallowCNN AUPRC - comp3 [CI] |
|:--|--:|:--|:--|:--|:--|
| T cell | 229 | 0.540 / 0.573 | 0.541 / 0.554 | -0.020 [-0.071, +0.060] | -0.033 [-0.067, +0.018] |
| K562 | 267 | 0.606 / 0.621 | 0.565 / 0.542 | -0.079 [-0.125, -0.031] | -0.098 [-0.133, -0.055] |
| GM12878 | 267 | 0.647 / 0.621 | 0.627 / 0.592 | -0.029 [-0.082, +0.035] | -0.054 [-0.079, -0.021] |

The decision rule returns "falsified" (composition-only is as good as or better than the sequence models). The verdict on the packaged test chromosomes only (chr19-22, 40-45 positives, 4 chromosomes) is the same (`verdict.json`, `sensitivity_chr19_22`).

- **Sensitivity to the definition:** D2, D3 and D4 for dELS give XGBoost minus comp3 AUPRC point estimates between -0.130 and -0.002 in all nine cells, i.e. no definition shows a gain. The chromosome-cluster intervals are not all below 0: six of the nine include 0 (upper bounds up to +0.019; T cell D2 +0.016 and D4 +0.002, K562 D3 +0.009, GM12878 D2 +0.014, D3 +0.019 and D4 +0.006). The 'falsified' verdict therefore rests on the D1 decision rule (0 of 3 biosamples reach +0.03 with a lower bound above 0) plus this consistent sign of the point estimates, not on every D2-D4 interval excluding 0.
- **Natural base rate (`full` set; 96-99% positives):** comp3 AUROC 0.688 / 0.815 / 0.883 vs XGBoost 0.604 / 0.732 / 0.820 (T / K562 / GM12878). Composition separates only-in-X dELS from all-3 dELS fairly well on the unmatched distribution and a sequence model does not add to it. AUPRC is near 1 only because positives are 96-99% of the set.
- **Repeat-matched set** (point estimates only, not bootstrapped): XGBoost AUROC 0.547 / 0.557 / 0.596 vs comp3 0.510 / 0.533 / 0.589. XGBoost is slightly ahead there; no interval, so it is not evidence of a gain.
- **Reading and limits.** All-3 dELS are rare (229-267 elements in total, about 170-210 negatives per training fold), so these models are very data-limited; a failure to beat a 3-feature logistic regression here does **not** show that sequence cannot encode dELS specificity, only that this training set cannot show it. comp3 also uses continuous GC/CpG/repeat values inside the matching bins, so matching leaves residual composition signal (comp3 matched AUROC 0.54-0.65).
- **Exploratory, not part of the rule (PLS and pELS):** XGBoost beats comp3 on D1 matched sets, with chromosome CIs above 0: PLS +0.117 [+0.093, +0.143] (T), +0.138 [+0.102, +0.185] (K562), +0.056 [+0.028, +0.090] (GM12878) AUPRC, XGBoost matched AUROC 0.656 / 0.735 / 0.611; pELS +0.073 / +0.085 / +0.044, AUROC 0.614 / 0.646 / 0.587. D2 and D4 agree in sign; D3 is smaller (PLS GM12878 D3 +0.021, interval includes 0). These were looked at after the precommitted cell, so treat them as hypothesis-generating. They show specificity is partly learnable beyond three composition features in the classes where all-3 elements are plentiful (PLS 1,739-1,823, pELS 1,186-1,232 per biosample).

## Prediction (b): pairwise difficulty follows lineage distance (dELS, XGBoost, matched) - SUPPORTED
Rule: AUROC(K562 vs T) > AUROC(GM12878 vs T) and AUROC(K562 vs GM12878) > AUROC(GM12878 vs T), each difference's chromosome-CI lower bound above 0. Observed, out-of-fold, matched (n positives 5,125 / 4,656 / 11,651):

| pair (positive vs negative) | comp3 AUROC [CI] | XGB-6mer AUROC [CI] | ShallowCNN AUROC [CI] |
|:--|:--|:--|:--|
| K562 vs T cell | 0.538 [0.506, 0.561] | 0.720 [0.701, 0.735] | 0.648 [0.616, 0.678] |
| GM12878 vs T cell | 0.512 [0.493, 0.531] | 0.602 [0.589, 0.617] | 0.599 [0.582, 0.621] |
| K562 vs GM12878 | 0.516 [0.502, 0.532] | 0.724 [0.711, 0.738] | 0.659 [0.647, 0.672] |

Differences (paired chromosome bootstrap, 1,000 replicates): K562-T minus GM-T = +0.118 [+0.099, +0.137]; K562-GM minus GM-T = +0.122 [+0.101, +0.143]. Both clear, so the rule returns "supported". The same holds on chr19-22 alone (+0.140 [+0.044, +0.172] and +0.124 [+0.088, +0.158]). Composition alone is near chance for every pair (0.51-0.54), so the signal is not GC, CpG or repeat content.

Zero-shot, saved notebook-07/11 cCRE models on chr19-22 (matched; the score of A's model minus B's model), AUROC: K562 vs T XGB 0.768 / CNN 0.773, GM12878 vs T 0.662 / 0.715, K562 vs GM12878 0.739 / 0.807. They separate biosample-specific elements about as well as, or better than, models trained on this task. The ordering of GM12878-vs-T as the hardest pair holds for them too (no interval computed; 4 chromosomes).

Exploratory (PLS and pELS, XGBoost, same matched sets): lineage ordering is weaker and class-dependent (PLS 0.594 / 0.537 / 0.532 for K562-T / GM-T / K562-GM; pELS 0.564 / 0.522 / 0.575); comp3 is 0.50-0.52 throughout. For PLS, K562 vs GM12878 is not above K562 vs T, so the "lineage distance" pattern is a dELS result in this run.

**Limits of (b).** It shows only that the three pairs differ in difficulty in the predicted order. Other explanations are not excluded: K562 is a leukemia line while GM12878 and the T cell sample are normal-derived (a cell-line vs primary-cell axis coincides with myeloid vs lymphoid); the three tasks have different sample sizes (4,656 to 11,651 positives per class after matching), and training-set size affects AUROC; the cCRE annotations of the three biosamples come from different assay sets. Training-seed variance is not in the intervals.

## Lineage-motif ablation (supporting analysis, no verdict): no clear own-lineage effect
In only-in-X dELS elements on chr19-22 (about 630-1,500 with hits), hits of the lineage motifs (JASPAR 2024 matrices as selected by name and printed in the run log: K562 MA0035.5 GATA1, MA0140.3 GATA1::TAL1, MA0091.2 TAL1::TCF3; GM12878 MA0154.5 EBF1, MA0014.4 PAX5, MA0080.7 Spi1; T cell MA0002.3 Runx1, MA0511.2 RUNX2, MA0684.3 RUNX3, MA0769.3 TCF7, MA0768.3 Lef1; relative PWM score at least 0.85) were composition-preserving shuffled and the mean drop in the D1 model's logit was compared with 40 random same-width non-hit shuffles per cell (`lineage_ablation.csv`). Of 36 (model, biosample, lineage) tests, 6 have one-sided p at most 0.05 (the smallest p possible with 40 nulls is 0.024; no multiplicity correction): 2 of 6 own-lineage tests (K562 XGBoost, drop 0.047 vs null 0.016; GM12878 ShallowCNN, 0.0087 vs 0.0043) and 4 of 12 other-lineage tests. Own-lineage motifs are therefore not distinguished from other lineages, and the effects are small in logit units. The D1 dELS models themselves are near chance (above), so this ablation has little to attribute; the result is "no evidence", not "no motif effect". The motif sets are the project's own choice from general knowledge of lineage TFs (K562 GATA1/TAL1, B-cell SPI1/EBF1/PAX5, T-cell TCF7/LEF1/RUNX), not taken from a verified reference in this run (the matrix IDs above come from the committed log, but the assignment of each TF to a lineage was not checked against a primary source, so the ablation stays labelled unverified); the match threshold is arbitrary and was not varied.

## Deviations from the precommitted design (Amendment 1, before the full run)
1. **Adjacency rule.** Smoke v1 showed the any-bp rule excluded 57-74% of elements (about 2,200 of 3,000 T-cell positives) because 1 kb windows around neighbouring elements touch. Primary rule became "different-accession element with at least 50% window overlap"; the any-bp rule is kept as D4. In the full run the 50% rule excluded 28,799 / 29,314 / 30,130 of 42,595 / 57,246 / 64,426 elements as ambiguous (47-68% of each table).
2. **Out-of-fold evaluation.** With only about 15-25 all-3 dELS on chr19-22 the original floor of 30 test elements would have skipped the primary cells; evaluation moved to out-of-fold over all chromosomes (the packaged-test result is reported alongside). Predictions (a), (b) and the rule are unchanged.
3. **Budget:** ShallowCNN only for dELS; D2-D4 with one XGBoost seed; 200 bootstrap replicates. Smoke v1 and v2 were smoke runs on subsamples (3,000 and 15,000 positives per table) and are not results; the full run is version 3.

## What this does not show
- No claim about biosamples beyond these three; "specific" depends on assay coverage, and a wider ENCODE panel was not used. Some "only-in-X" elements are probably active in other cell types, and some "all-3" elements are probably housekeeping-like (promoter-proximal), which is also why composition separates them.
- The PAIR and D1 comparisons use different negative sets than the earlier cCRE-vs-background benchmarks; AUPRC here is not comparable to those results.
- Labels are annotations (DNase plus histone marks), not validated activity. Chromosome-cluster intervals reflect chromosome sampling only. The CNN was trained with at most 15 epochs and 2 seeds, a lighter protocol than XGBoost; its deficit relative to XGBoost here should not be read as an architecture result.
- Homology flags in the packaged tables were not used to filter elements; a paralog or repeat family shared between train and test folds of the same pair could inflate the PAIR AUROCs. The matching on repeat fraction does not remove that.
