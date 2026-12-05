# 4. Discussion (draft)

> Draft status: see `README.md`. Numbers are those of Section 3; no new results appear here. Statements about prior literature are deliberately absent until the related-work
> paragraph has verified references. [TODO for authors: add related work and position the findings against it.]

## 4.1 What the experiments show

**The measured signal depends strongly on the evaluation design.** Random negatives inflate AUROC by 0.07-0.09 over GC-matched negatives, and GC and CpG content alone separate
promoter-like elements from random background at AUROC 0.88-0.90. Matching the test set on GC and CpG removes 0.09-0.17 AUROC from k-mer XGBoost, and adding repeat fraction removes a
further 0.010-0.025, leaving about 0.69-0.75. The composition signal is spread across many k-mers rather than concentrated in CpG-containing ones. Two further observations point the same way: promoter-like
elements are not easier than proximal enhancer-like ones once the test set is matched, and transfer between biosamples is much weaker for elements specific to the test biosample than for shared elements.
We read these as a reason to report matched-set results, and per-class and per-specificity results, beside pooled numbers.

**Whether a CNN beats a k-mer model depends on the tuning each receives.** Modest tuning of XGBoost removes the CNN advantage in T cell and K562 and shrinks it in GM12878; giving the CNN an architecture
search of comparable size brings back a matched-test gap of about +0.04 to +0.05 for the convolutional family in all three biosamples. Neither statement alone is a fair summary. The gap is also modest in absolute
terms, is measured with single-seed models, and varies by architecture and biosample. We therefore do not claim that CNNs are generally better than k-mer models, only that, under a matched-budget search, a convolutional
CNN reached a higher matched-test AUROC than the best validation-selected 6-mer XGBoost in the three biosamples we tested.

**Where the CNN edge sits.** In GM12878 the edge disappears under k-let shuffles that break local arrangement and survives 100 bp block shuffles, which places it in local sequence arrangement at roughly 7-100 bp. Longer
or spaced k-mers did not recover it for XGBoost at this data size. This is consistent with CNNs using longer or more degenerate patterns than 6-mers can express; it does not identify which patterns, and our own motif analysis
(below) does not help. The learning-curve result sharpens the picture only partly: a wide CNN leads with enough data in all three biosamples, but the GM12878-specific crossover pattern did not replicate.

**Interpretation claims need a null.** Only 0.4% of first-layer filters match a known motif at a controlled false discovery rate, and a permissive threshold flags every filter. The planted-motif calibration shows the
matcher can recover strongly planted motifs, so the low yield is not simply a matcher failure; it does not cover weak or degenerate motifs, and it does not show that the unmatched filters encode nothing. We therefore make no
claim that the CNNs have learned known regulatory motifs.

**Splits.** Re-splitting by sequence-similarity clusters lowers AUROC, but the cluster test sets had a very different positive rate and cluster-size mix. With size and positive rate matched, roughly half to two thirds of
the gap disappears, and a residual of +0.016 to +0.028 remains for XGBoost and ShallowCNN. That residual is compatible with some leakage across the chromosome split and equally with any other population difference that the matching did
not remove. The similarity measure we used is precise but insensitive, so the cluster split is not a homology-free evaluation either.

## 4.2 What the experiments do not show

- **No claim of biological mechanism.** The CpG gradient across element classes is largely circular with the registry's own class definitions, and methylation is consistent with it, but TF occupancy did not follow it. Scores related weakly
  or not at all to functional assays beyond DNase (STARR-seq rank association below DNase alone; CRISPRi hits not predicted better than a distance baseline), and the STARR result depends on a column whose meaning we could not confirm.
- **No claim about pretrained language models.** They were held back; nothing here compares them with the models above.
- **Seed and search variance is mostly unmeasured.** Equal-budget searches used one training seed per trial, intervals mostly cover test-window or chromosome resampling, and the four test chromosomes differ from each other by more than
  most model gaps.
- **Several decision thresholds are conventions of ours.** In particular the 0.02 AUROC bar in the cluster control sits within 0.001 of two cells.
- **Matched sets bound rather than measure.** Quantile-bin matching is coarse; a composition model still scores 0.53-0.55 after full matching.
- **Mixed registry versions.** T cell uses a v4 annotation and K562 and GM12878 v2, so we compare model families within a biosample, not absolute performance across biosamples.

## 4.3 Lessons for evaluation

1. Report matched-set AUROC next to the pooled number, and say which composition variables were matched.
2. Compare model families under stated and comparable tuning budgets, in both directions, and report the gap as a function of budget.
3. Test interpretability claims against a shuffled null and calibrate the matcher with planted signal.
4. When a split changes the test population, control the population before attributing a change in AUROC to leakage.
5. State decision rules before running, and report outcomes that fall on the wrong side of them, including a rule that turned out to be badly specified (the shuffle ladder).

## 4.4 Reproducibility

Each experiment has a notebook, a run record with logs and pinned kernel versions, and a write-up; code is in the project repository, and tables, run records and trained models are public on Hugging Face under the
`PxALabs` organisation. The data licences differ by artefact (documented on each card), and the repeat-coverage dataset carries an unresolved third-party licence note.

## 4.5 Future work

- Evaluate pretrained genomic language models against the baselines and controls defined here (held back in the present work).
- Replicate the attention-family tuning search in K562 and T cell, and add seed ensembles to the equal-budget comparison.
- Separate the residual in the cluster control from other population differences, for example by matching on cluster-size mix and repeat content as well as size and positive rate.
- Test whether the CNN edge reflects specific longer or degenerate motifs, using attribution methods with a null and, where possible, experimental data.
