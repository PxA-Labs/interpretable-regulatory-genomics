# %% [markdown]
# # 24 - Does the K562 model score track functional readouts beyond composition and DNase? (experiment W3.1)
#
# Two external K562 functional readouts, K562 ONLY (no statement about GM12878, T cells or any other cell type):
#  A. ENCODE K562 STARR-seq (experiment ENCSR312UQM, element table ENCFF253GJJ, GRCh38): rank correlation of the saved K562 models' scores with STARR activity.
#  B. CRISPRi element-gene benchmark (EngreitzLab/CRISPR_comparison, training_K562, GRCh38): among tested elements that overlap a K562 cCRE (ENCFF464BRU),
#     does the model score separate CRISPRi hits (Regulated = significant and negative effect) from tested non-hits better than distance-to-TSS and DNase signal?
# Sources and access checks: docs/data/w31_sources.md (opened 2026-12-03).
#
# Models: the saved K562 models of notebooks 07 (ShallowCNN, AttnCNN) and 11 (wide 6-mer XGBoost), seeds 0-2, seed-averaged probability, no retraining.
# They were trained to separate K562 cCREs from GC-matched background on chromosomes other than 19-22. To avoid scoring sequence the models trained on,
# BOTH analyses use only regions on the held-out chromosomes chr19-22 (the same four test chromosomes as notebooks 07-15). Each 1,000 bp scoring window is centred on the
# region midpoint. Held-out counts (from the sources check): CRISPR 487 elements / 2,517 pairs (62 hits), STARR 10,246 rows.
#
# PRECOMMITTED READING (written before any run):
#  Composition covariates C: GC fraction and CpG observed/expected of the scoring window (a repeat fraction is not available for these windows; stated limitation).
#  DNase covariate D: mean K562 DNase-seq signal (ENCSR000EOT, ENCFF413AHU and ENCFF936BDN averaged) over the window, log1p.
#  Partial Spearman: ranks of all variables, then residuals after regressing on [ranks of covariates and their squares], then Pearson correlation of residuals.
#  A. Activity = first value column of ENCFF253GJJ (labelled log2FoldChange). Per model family (xgb_wide, shallow_cnn, attn_cnn; no pooling of families):
#     G_C  = partial Spearman(score, activity | C);   G_CD = partial Spearman(score, activity | C, D).  Reported also: partial Spearman(D, activity | C).
#     95% CI: block bootstrap over 1 Mb genomic blocks (1000 draws).
#     H1 (functional signal beyond composition): G_CD above 0.05 AND the lower CI bound above 0 (DNase is always in the conditioning set, so G_C alone never decides).
#     H0: otherwise (point estimate at or below 0.05, or the interval includes 0). G_C is reported without a rule.
#     Sensitivity: activity replaced by log2(outputCount/inputCount) from the same file; also the Spearman between the two (printed; if far from 1 the column meaning is unconfirmed).
#  B. Unit: tested element-gene pairs whose element overlaps a K562 cCRE, chromosomes chr19-22. Predictors: model score (per family), minus distanceToTSS, DHS.RPM (benchmark column).
#     Metric: AUPRC (primary). 95% CI: cluster bootstrap over elements (1000 draws). Reported with the prevalence (AUPRC of a random ranking).
#     H1 (model adds ranking information over the simple baselines): for a family, AUPRC(model) minus max(AUPRC(distance), AUPRC(DHS.RPM)) has a lower CI bound above 0
#        (the max is re-selected inside each bootstrap draw, a conservative choice).
#     H0: otherwise. With about 60 positive pairs, wide intervals are expected; a wide interval including 0 is "not shown", not "no effect".
#  Limitations stated in advance:
#   - Circularity: cCREs are defined from DNase and histone marks, the CRISPR and STARR libraries were selected using the same marks, and the models were trained on cCRE labels,
#     so agreement is partly built in. The DNase-only baseline is the answer to this, and it is always included.
#   - Plasmid STARR-seq favours GC-rich fragments; GC and CpG are conditioned on, but nonlinear composition effects beyond squares are not.
#   - STARR table: windows called significant (both directions), so activity is range-restricted and selected; the column semantics are unconfirmed (see w31_sources.md).
#   - CRISPRi hits depend on power and on dataset (Gasperini2019, Nasser2021, Schraivogel2020 differ in design); no per-dataset adjustment in the primary analysis.
#   - Only four chromosomes; autocorrelated STARR windows handled by block bootstrap only.
#  A pass would show only that model scores carry rank information about these readouts after conditioning; it would not show the model uses mechanism.
# No pretrained language models. CPU only (no accelerator).
