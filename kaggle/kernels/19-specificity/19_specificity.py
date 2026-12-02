# %% [markdown]
# # 19 - Specificity under composition control (W2.1)
#
# Question (from `docs/research/novelty_and_next_experiments.md`, W2.1): inside a fixed element class (dELS first, then PLS and pELS), can sequence
# separate biosample-specific cCREs from cCREs active in all three biosamples (T cell, K562, GM12878), once matched on GC, CpG obs/exp and repeat
# fraction (length is fixed at 1,000 bp)? Plus a pairwise "which biosample" task between biosample-specific elements, and a lineage-motif ablation.
#
# DESIGN (fixed before the run)
#  * Membership: an element of biosample X is "in" biosample B if its ENCODE cCRE accession is a positive of B in the packaged tables.
#    "Adjacent" elements (their 1 kb window overlaps a positive of B by at least 1 bp, but the accession differs) are ambiguous and are EXCLUDED
#    from every group in which they would count as absent from B ("exclude adjacent cCREs").
#  * Definitions, all within one class c and one biosample X (the sensitivity analysis; the primary one is D1):
#      D1 (strict)   positive = only in X (absent from both others, no adjacent element);        negative = in all 3
#      D2 (loose)    positive = absent from at least one other biosample and nothing ambiguous;  negative = in all 3
#      D3 (vs any)   positive = only in X;                                                       negative = in X and at least one other biosample
#    PAIR: biosample A vs biosample B, positive = only-in-A elements of class c, negative = only-in-B elements of class c.
#    A wider ENCODE biosample panel is not used here (not packaged); the results are conditional on three biosamples.
#  * Splits are the packaged chromosome splits (train / val / test = chr19-22). NO downsampling happens before splitting: models train on all
#    available rows with class weighting. Evaluation sets (test chromosomes only): `full` (natural base rate), `gc_cpg_matched` (8x8 quantile
#    cells of GC and CpG obs/exp, as notebooks 08/13/14) and `gc_cpg_rep_matched` (adds 6 repeat-fraction bins). Base rate and AUPRC are reported
#    for every row, with AUPRC minus base rate (AUPRC of a no-skill score equals the base rate).
#  * Models: composition-only logistic regression (GC, CpG obs/exp, repeat fraction), XGBoost on 6-mer frequencies, ShallowCNN trained on the
#    task (D1 and PAIR only), and the SAVED notebook-11 XGBoost and notebook-07 ShallowCNN "is a cCRE in X" models applied zero-shot.
#  * Uncertainty: 95% intervals from a window bootstrap and a chromosome-cluster bootstrap (resample the test chromosomes) as in notebooks 13/14.
#    Only four test chromosomes exist, so chromosome intervals are coarse by construction.
#
# PRECOMMITTED PREDICTIONS (from the W2.1 definition; written before any run)
#  (a) Specificity beats composition: on D1, class dELS, `gc_cpg_matched` set, XGBoost-6-mer AUPRC minus composition-only AUPRC is at least 0.03
#      with the chromosome-cluster 95% interval lower bound above 0, in at least 2 of the 3 biosamples.
#  (b) Pairwise difficulty follows lineage distance (K562 is myeloid/erythroid, GM12878 and T cell are lymphoid): on PAIR, class dELS, XGBoost-6-mer,
#      `gc_cpg_matched` set, AUROC(K562 vs T cell) > AUROC(GM12878 vs T cell) AND AUROC(K562 vs GM12878) > AUROC(GM12878 vs T cell), each difference
#      with chromosome-cluster 95% interval lower bound above 0.
#
# DECISION RULE
#  H1 (specificity is learnable beyond composition): prediction (a) holds.   H0: it does not.
#   (a) holds in 2-3 biosamples -> "supported"; in exactly 1 -> "mixed"; in 0 -> "falsified" (composition-only is as good as sequence models).
#   (b) both differences clear -> "supported"; exactly one -> "partial"; none -> "falsified" (pairwise difficulty does not track lineage distance).
#  Verdicts are computed in this notebook from the tables and written to verdict.json. A failed prediction is reported literally. Cells with fewer
#  than 30 test positives or negatives, or fewer than 50 training positives or negatives, are skipped and listed.
#  Lineage-motif ablation (supporting analysis, no verdict): in only-in-X dELS test elements, JASPAR 2024 hits of the lineage motifs of each
#  biosample (K562: GATA1, TAL1; GM12878: SPI1, EBF1, PAX5; T cell: TCF7, LEF1, RUNX1-3) are composition-preserving shuffled, and the drop in the
#  task model's logit score is compared with the same number and width of shuffled windows at random non-hit positions (permutation null of the
#  mean drop; one-sided p). Matching threshold: relative PWM score >= 0.85. The reading "own-lineage motifs carry specificity" needs the own-lineage
#  drop to exceed the random null and the other lineages' drops, in the same biosample.
# No pretrained language models. Training uses only train/val chromosomes; test chromosomes are never used for fitting or model selection.
