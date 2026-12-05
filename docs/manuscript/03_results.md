# 3. Results (draft)

> Draft status: see `README.md`. Every number below is copied from the results document named in brackets, which in turn cites its run record.
> Intervals are those reported there; most are test-window or chromosome-cluster bootstraps and do not include training-seed variance unless stated.
> This section reports outcomes against the rules written before each run. Where a rule was met only literally, or was badly specified, the text says so.
> Interpretation is kept to what each experiment can support; the Discussion is not written.
> [TODO for authors: the Introduction lists RQ1-RQ5 only. Sections 3.6-3.10 answer further questions added later (negative-set cleanliness, equal-tuning budget, homology and
> clustered splits, debiasing, function and conservation); the research-question list and contribution statement need extending to match.]

All AUROCs are on the canonical chromosome split (test chr19-22) unless stated. "Matched" is the GC+CpG-matched test subset (8x8 bins), "repeat-matched" adds
repeat fraction (6x6x6 bins). The matched sets are sub-populations with lower AUROC than the full task, so they are compared across models, not with the full-set numbers.

## 3.1 Composition explains much of the apparent signal (RQ1)

**Negative-set choice.** With XGBoost on 4-mers, AUROC against random negatives exceeds AUROC against GC-matched negatives by 0.071 (GM12878), 0.081 (K562) and 0.086
(T cell) [`phase1_unified_baselines.md`]. GC fraction alone scores 0.51 on GC-matched negatives (the matching works) but 0.82-0.90 on random negatives. Models trained on
random negatives lose 0.14-0.17 AUROC on GC-matched test sets; flanking-trained models lose 0.11-0.13 [same].

**What survives GC matching.** Dinucleotide frequencies alone reach 0.74-0.80 on GC-matched negatives [`phase1_unified_baselines.md`]. The hypothesis that this is mostly CpG
was not supported by the feature ablation: removing every CG-containing k-mer costs 0.007-0.009 AUROC at k=4 and 0.015-0.021 at k=6 [`cpg_ablation.md`]. Matching the test
set on GC and CpG o/e removes 0.09-0.17 AUROC, leaving 0.699-0.759 for k=4/k=6 XGBoost, while logistic regression on GC and CpG o/e falls to 0.51-0.52. The composition
signal is therefore spread over many k-mers rather than carried by explicit CpG features; the ablation gives a lower bound on CpG use only.

**Repeat content.** Adding repeat fraction to the matching lowers every sequence model by 0.010-0.025 AUROC, leaving about 0.69-0.75 [`repeat_control.md`]. Model ranking is
essentially unchanged, so the small CNN advantage reported there is not a repeat artefact. A six-feature composition model falls to 0.53-0.55 after full matching, not to
0.50, so the matching is coarse and the matched AUROCs are upper bounds on signal independent of these features.

**k-mer length.** On GC-matched data AUROC rises monotonically to k=6 (XGBoost 0.835 / 0.862 / 0.882 for GM12878 / K562 / T cell), with +0.003 to +0.004 from k=5 to k=6
[`phase1_unified_baselines.md`].

## 3.2 Are CNNs better than a tuned k-mer baseline? (RQ2)

**Single-run tuning (notebooks 07-11).** A tuned ShallowCNN first appeared to edge untuned 6-mer XGBoost on all three biosamples [`cnn_tuned.md`]. Tuning XGBoost with a
24-configuration validation search raised it by 0.005-0.008 full-set AUROC, and the CNN advantage disappeared in T cell and K562: ShallowCNN minus tuned XGBoost was -0.004
and -0.002 on the full set, with AttnCNN level or worse (K562 -0.011 full, -0.020 matched); GM12878 stayed modestly in favour of the CNNs (+0.004 / +0.005 full, +0.012 /
+0.013 matched) [`xgb_tuned.md`]. Lifting the tree cap and widening the search added a further 0.001-0.003 full and 0.003-0.006 matched, leaving the GM12878 edge at about
+0.001 full and +0.007 matched for ShallowCNN [`xgb_wide.md`].

**Uncertainty (notebook 13).** Gaps between seed-averaged ensembles, with chromosome-cluster intervals, show the GM12878 edge is not a test-sampling artefact: ShallowCNN
minus wide XGBoost is +0.012 and AttnCNN +0.020 on the matched set, with every leave-one-chromosome-out value positive for ShallowCNN [`wave1_uncertainty.md`]. It is not
uniform: ShallowCNN is level in K562 (+0.000) and T cell (-0.006, interval including 0), AttnCNN is ahead in T cell (+0.015) and behind in K562 (-0.012). The per-chromosome
spread across chr19-22 (0.031-0.049) is larger than any model gap (largest 0.022), so a single pooled test number is one draw from a heterogeneous set [same].

**Where the GM12878 edge comes from.** On the saved models, 6-let shuffles (identical 6-mer composition) cost the CNNs 16-24% of their above-chance signal and XGBoost none, and
100 bp block shuffles cost every model at most 0.010 AUROC [`shuffle_ladder.md`]. The edge is therefore localised to local sequence arrangement at roughly 7-100 bp rather than 6-mer
composition or long-range order; this is consistent with, not proof of, CNNs using longer or more degenerate patterns, and the shuffled windows are off-distribution for CNNs. The precommitted rule for this experiment returned "explained by low-order composition" literally; the write-up argues the rule was badly
specified (shuffled windows are off-distribution for CNNs) and does not rely on that verdict. Giving XGBoost 8-mer or spaced k-mer features does not recover the edge: both do
worse than 6-mers at this data size [`longk_xgb.md`].

**Equal tuning budget (W2.4).** With random search of up to 64 trials per family on GM12878, the CNN-minus-XGBoost matched gap did not close with budget: +0.051 for the
convolutional CNN (N = 64) and +0.025 for the attention CNN (N = 32, the search was cut short), selected on validation [`tuning_budget.md`]. The gap is negative at N = 1 and
positive from about N = 4 [`tuning_budget_replication.md`]. Replicated for the convolutional family only in K562 and T cell with the same configurations and seeds, the gap at N = 64
is +0.042 [+0.035, +0.050] and +0.042 [+0.033, +0.051] (precommitted rule: H0 in both) [`tuning_budget_replication.md`]. These are single-seed models; the attention family was not
replicated; and the same 64 configurations were used in every biosample, so this replicates the protocol, not independent searches. Together with the single-run results above, the
edge is absent or small against a moderately tuned XGBoost but appears when the CNN receives an architecture search comparable in size to XGBoost's.

**Learning curves (W4.4).** On GM12878 there is no single crossover: 8- and 32-filter CNNs lose at every training size (by 0.03-0.13), a 128-filter CNN overtakes 6-mer XGBoost only
at 100% of the data, and a 256-filter CNN leads from 10% [`learning_curves.md`]. At 1-3% of the data the best CNN is at most level. No curve had flattened. **This did not
replicate** in K562 and T cell: the 256-filter CNN leads at 30% and 100% (+0.011 to +0.014 matched) and ties at 1-3%, but the 10% edge and the 128-filter edge at 100% do not
carry over [`learning_curves_replication.md`]. We therefore report only that a wide CNN leads with enough data, not the GM12878-specific crossover pattern.

## 3.3 Cross-biosample transfer (RQ3)

Transfer of XGBoost 4-mer models between biosamples costs 0.004-0.027 AUROC against in-domain scores [`phase1_unified_baselines.md`]. On test positives that are also positives in the
training biosample AUROC is 0.90-0.93; on positives specific to the test biosample it falls to 0.70-0.86 (largest gap K562 to GM12878, 0.909 against 0.697) [same]. Stratifying by
class shows class mix explains part of this: the shared-minus-specific gap persists within class (about 70% of the pooled gap for the K562-GM12878 pairs, 42-51% for pairs involving
T cell), and specific dELS are hardest (0.65-0.74 AUROC) [`transfer_by_class.md`]. Pooled transfer AUROC therefore overstates transfer to cell-type-specific regulation.

## 3.4 What separates promoter-like, proximal and distal elements (RQ4)

On GC-matched four-class data, promoters look easiest on the full test set (0.93-0.94), but GC and CpG o/e alone give 0.88-0.90; on the matched subsets pELS is as separable as PLS
(0.685-0.728 against 0.697-0.717) and only dELS stays lowest (0.658-0.672), with F1 of 0.22-0.34 [`multiclass_shap.md`]. SHAP mass on CG-containing 4-mers falls from PLS
(0.37-0.42) through pELS (0.30-0.34) to dELS (0.27-0.29), against 0.18 expected if used in proportion to count [same]. Twelve PLS, seven pELS and five dELS k-mers are in the top 20
of all three biosamples with consistent direction. CpG methylation (WGBS in two cell lines) is lower in all three classes than in CpG-matched background and lower still in PLS and pELS than
in dELS (PLS and pELS are similar, and their order reverses between the two cell lines), which is consistent with a PLS/pELS-then-dELS pattern; TF occupancy did not follow it (rule not met), and the CpG gradient is largely circular with the registry's class definitions
[`cpg_bio_followup.md`].

## 3.5 Do CNN filters match known motifs? (RQ5)

Using a documented column-correlation matcher against JASPAR 2024 (879 motifs) with a shuffled-motif null (not Tomtom), 16 of 3,699 first-layer filters (0.4%) match at q < 0.05 and
24 of 30 models have none [`motif_fdr.md`]. A loose threshold flags every filter (best-motif raw p < 0.05 for 100%), so permissive reporting cannot distinguish motif content from chance. Only
ZEB1 recurs in 3 of 5 seeds (K562 ShallowCNN), and the two filters inspected share a generic CAGGTG E-box core. A planted-motif calibration found the matcher sensitive to strongly planted motifs
(recovery 66.7% at q < 0.05 at 20% prevalence and strength 1.0, null false-positive rate 0/384) [`planted_motif_w13.md`], so the low yield on real models is not simply a matcher failure,
though the calibration does not cover weak or degenerate motifs. On a planted spacing-grammar benchmark, CNNs beat k-mer XGBoost in 7 of 7 cells, which holds by construction because k-mer features
cannot encode distance [`planted_grammar.md`]; it does not show that real regulatory grammar is learned.

## 3.6 Are the negatives clean? (notebook 13)

Of the GC-matched negatives, 7.2-10.0% overlap cCREs of the other two biosamples by any base (4.9-7.1% by at least half the window) [`wave1_uncertainty.md`]. Within GC/CpG cells, models score
these higher by +0.079 to +0.121, against +0.008 to +0.025 for a composition-only model, so composition does not explain it. Removing them raises AUROC by +0.005 to +0.012 for every model, leaving
rankings unchanged. They may be genuinely biosample-specific elements rather than label noise; the study cannot tell.

## 3.7 Specificity and shortcut reliance (W2.1, W2.2)

The prediction that sequence models beat composition for biosample-specific dELS was **falsified**; the prediction that pairwise difficulty follows lineage distance was **supported**
[`specificity_w21.md`]. A shortcut-reliance score computed along a strictness curve returned **H0**: the strictness axis is valid, but model rank was not stable across biosamples and the score
did not predict the drop on an independent control [`shortcut_reliance_w22.md`]. We do not recommend that score on this benchmark.

## 3.8 Homology, clustered splits and the label-stratified control (W3.3)

**Near-duplicates.** Excluding evaluation rows with 8-mer Jaccard >= 0.3 to training changes XGBoost AUROC by -0.0025 on average (range -0.0060 to -0.0001) [`phase1_unified_baselines.md`].

**Cluster split.** Re-splitting by 8-mer Jaccard clusters (tau = 0.20) lowers AUROC by 0.037-0.054 for XGBoost and ShallowCNN in every biosample (precommitted rule H1) [`clustered_resplit.md`]. The
similarity measure is precise but insensitive (recall 0.17% against BLAST-supported pairs), and the cluster test sets had positive rates of 0.23-0.28 against 0.50, so this gap cannot be read as
leakage.

**Control.** Re-assigning the same clusters so every split matches the chromosome split's size and positive count (positive rate 0.500 in all nine splits) leaves a residual chromosome-minus-cluster
gap of +0.016 to +0.028 for XGBoost and ShallowCNN, with intervals above zero, about 36-54% of the unstratified gap [`cluster_control_w33.md`]. The precommitted rule returned H0 narrowly (XGBoost meets the
0.02 bar in 2 of 3 biosamples, ShallowCNN in 1 of 3; the 0.02 threshold is our convention). Roughly half or more of the earlier drop disappears when size and positive count are matched (less than half in T cell), while a smaller residual remains whose cause
this design cannot separate: the stratified test sets still differ in cluster-size mix, GC and repeat content.

## 3.9 Debiasing (W4.2)

Training-time reweighting or matched sampling against GC/CpG raises matched-test CNN AUROC by +0.054 [+0.047, +0.060] (K562) and +0.034 [+0.028, +0.040] (GM12878) for reweighting, with a full-test
cost of 0.031-0.033 for reweighting and 0.037-0.042 for matched sampling [`debiasing.md`]. An adversarial (gradient reversal) arm made matched AUROC worse (-0.130, -0.133). XGBoost gains from the same arms (+0.020 to +0.034), so the benefit is not
CNN-specific. The full-set drop is expected and does not itself show a shortcut was removed.

## 3.10 Function and conservation (W3.1, W3.2)

K562 STARR-seq: within windows called significant, the score of two of three model families carries rank information beyond GC, CpG and DNase, but DNase alone predicts activity better than any model;
this reading is conditional on the first value column of the ENCODE file being an activity measure, which we could not confirm [`k562_functional.md`]. CRISPRi hits were not predicted better than a
distance or DHS baseline (H0 for all three families). Adding conservation (phyloP) to k-mers raises AUROC by +0.007 to +0.016 pooled, but the predicted ordering of gains across classes was not supported
(H0) [`conservation.md`]; CNN attribution enrichment at conserved non-CpG bases formally met its rule with a small effect.

## 3.11 Threats to validity specific to these results

- Most CNN-versus-XGBoost conclusions rest on single or few seeds; the equal-budget searches use one training seed per trial, and the intervals cover test-window resampling only.
- Several decision thresholds (0.02 AUROC gaps, 2-of-3 biosamples) are our conventions; two cells in 3.8 lie within 0.001 of the threshold.
- Matched test sets are sub-populations and the matching is coarse, so matched AUROCs bound, not measure, signal independent of composition.
- Test sets in the cluster analyses are different windows per split (unpaired); only one stratified assignment and one clustering rule were drawn.
- The registry versions are mixed across biosamples (see Methods), so absolute cross-biosample comparisons are avoided.
- Language-model and foundation-model results are not included; that work is held back.
