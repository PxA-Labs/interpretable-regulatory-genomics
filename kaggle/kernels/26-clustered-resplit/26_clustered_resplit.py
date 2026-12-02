# %% [markdown]
# # 26 - Does a homology-clustered split change the picture? (experiment W3.3; companion CPU kernel 26a builds and validates the clusters)
#
# Background: the canonical split holds out whole chromosomes (train chr1-14,X,Y; val chr15-18; test chr19-22). That does not remove paralogous or
# repeat-derived sequence shared across the split (DATA_CARD known issue 4: leakage untested). Here the same windows are re-split by 8-mer similarity clusters.
#
# Design (fixed before any run)
#  * Similarity: Jaccard index of the sets of canonical (strand-collapsed) 8-mers of each 1 kb window (kernel 26a; exact, all pairs, per biosample).
#    Clusters = connected components of the graph with an edge when Jaccard >= tau. tau grid {0.03, 0.05, 0.10, 0.20}.
#    PRIMARY tau = the lowest grid value for which the largest component holds <= 10% of the windows of that biosample (a lower tau is more conservative;
#    the cap stops one repeat family from becoming a super-cluster). If no grid value qualifies, 0.20 is used and flagged.
#  * Clusters are assigned WHOLLY to one split (largest cluster first, to the split with the largest remaining deficit against the chromosome-split
#    train/val/test sizes). A check asserts that no edge with Jaccard >= tau crosses splits.
#  * The similarity measure is validated in 26a on a random 4,000-window GM12878 sample against minimap2 (via the mappy package) and, on a stratified
#    pair sample, against Biopython Smith-Waterman local alignment (BLAST is not installed on Kaggle images; the tool actually used is recorded in the output).
#    "Alignment-supported pair" = aligned block >= 100 bp and identity >= 0.70 (minimap2: mlen/blen; Smith-Waterman: matches/aligned columns).
#  * Models retrained from scratch under BOTH splits with identical code (so only the split differs): XGBoost on 6-mer frequencies (notebook-11 selected
#    configuration per biosample, learning rate 0.1 and cap 1,500 trees for the budget), ShallowCNN (notebook-07 architecture, lr 1e-3, <= 30 epochs, patience 5),
#    3 seeds each; AttnCNN (1 seed) only if the GPU budget allows (recorded). Ensemble AUROC (seed-averaged probability) on the full test set.
#  * Gap = AUROC(chromosome-split test) - AUROC(cluster-split test), 95% bootstrap over clusters (500 replicates; the two test sets are resampled independently).
#
# PRECOMMITTED READING (written before any run)
#  H1 (the chromosome split was materially optimistic): for BOTH XGBoost-6mer and ShallowCNN the gap is > 0.01 with the 95% interval lower bound > 0 in at least 2 of 3 biosamples.
#  H0 (not materially optimistic): for BOTH models the interval UPPER bound is <= 0.01 in at least 2 of 3 biosamples.
#  Mixed otherwise (reported with the sizes). A negative gap (cluster split easier) is reported literally.
#  H2 (similarity measure usable as a homology proxy; decided in 26a): at primary tau, >= 50% of sampled Jaccard-defined pairs are alignment-supported (precision)
#     AND >= 50% of minimap2-defined homologous pairs have Jaccard >= tau (recall). If not, the clusters are reported as "not validated against alignment" and the
#     verdict on H1/H0 is stated as conditional on that.
#  Also reported (no rule): (a) leakage dose-response: AUROC of the chromosome-split models on test windows binned by max Jaccard to any train window;
#  (b) calibration per GC decile (mean predicted probability minus positive rate, ECE) in both splits; (c) CNN-minus-XGBoost gap under both splits (is the
#  notebook-13 GM12878 CNN edge preserved?); (d) composition of each test set (cluster-size distribution, GC, repeat fraction).
#  Caveats stated in advance: a cluster-split test set is enriched for unique, singleton sequences, so the gap mixes leakage with composition (control (a) separates part of
#  this); different test windows in the two splits, so the gap is unpaired; 3 seeds; single tau-rule; Jaccard of 8-mers is a heuristic and low-complexity or short
#  repeat sequence can link windows without homology; windows within a cluster are correlated (cluster bootstrap addresses sampling noise only).
# No pretrained language models.
