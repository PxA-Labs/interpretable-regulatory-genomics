# %% [markdown]
# # 29 - Learning curves: when does a CNN beat a tuned 6-mer XGBoost? (experiment W4.4)
#
# Context: on GM12878, with all training data, the CNNs beat 6-mer XGBoost on the GC+CpG-matched test set (notebook 13: ShallowCNN +0.012, AttnCNN +0.020 as 3-seed
# ensembles) and that edge is not reproduced by 8-mer or spaced k-mers (notebook 15). Open question: how does it depend on training-set size and on CNN capacity?
# Do CNNs only win with enough data, or is the edge present even at 1-3% of the data? A crossover, or a null (no CNN advantage at any size), are both acceptable results.
#
# REDUCED PRIMARY GRID (this run; the plan's full W4.4 grid is about 20 GPU-hours and exceeds this track's 4 GPU-hour ceiling):
#   biosample      : GM12878 only (the only biosample with a CNN edge in notebooks 13-15)           [plan: 3 biosamples]
#   training size  : 1%, 3%, 10%, 30%, 100% of the training windows (class-stratified, nested per seed) [plan: 7 sizes from 1%]
#   CNN            : ShallowCNN with 8, 32, 128, 256 filters; AttnCNN with 128 filters only          [plan: filters 8..256, both CNNs, 6 widths]
#   k-mer model    : XGBoost on 6-mer frequencies (4,096 features), same training subsets
#   seeds          : see SEEDS in the code (3 or 5, fixed by the smoke-run timing and written to protocol.json); the subsample drawn for a seed is shared by all models
#   NOT RUN (listed so nothing is silently dropped): T cell and K562; AttnCNN at filters other than 128; filters 16 and 64; sizes between those listed;
#   CNN learning-rate re-tuning per size and width.
#   Estimated cost of the plan's full grid: about 20 GPU-hours (the plan's figure; our own per-run timings from notebooks 07 and 11 put it at roughly 18-22 h).
#   Measured cost of this reduced grid is recorded in run.yaml and docs/results/learning_curves.md.
#
# Protocol shared by all models: same data, split (train chr1-14,X,Y / val chr15-18 / test chr19-22) and test sets as notebooks 07-15. Validation = the FULL validation set at every
# training size (a favourable amount of model-selection data at 1%, applied equally to both families); the test set is never used for any choice.
#   CNN   : AdamW (wd 1e-2), ReduceLROnPlateau on validation AUROC, reverse-complement augmentation and strand-averaged prediction, lr 0.003 fixed (the notebook-07 validation-selected
#           rate for GM12878; not re-tuned per size or width), batch 256, early stopping on validation AUROC, patience 8 "pseudo-epochs", cap 60 (one pseudo-epoch = one pass
#           over the subset, but never fewer than 25 optimiser steps, so that tiny subsets still get enough updates; the 25-step floor affects sizes up to about 7%).
#   XGBoost: two configurations per size: C0 = the notebook-11 validation-selected GM12878 configuration, and Csmall = a shallower, more regularised configuration
#           (max_depth 4, min_child_weight 5, reg_lambda 50, subsample 0.8, colsample 0.3, lr 0.05); chosen on validation AUROC with seed 0 at each size, then used for the remaining
#           seeds; cap 6,000 trees, patience 100. This is a 2-configuration search, not the full notebook-09/11 search at every size (limitation).
#
# PRECOMMITTED READING (written before any run). Primary quantity: GC+CpG-matched GM12878 test-set AUROC (as in notebooks 13-15); the full test set is reported alongside.
# For each training size f and seed s, gap(f,s) = AUROC(ShallowCNN-128, f, s) - AUROC(XGBoost 6-mer, f, s) (paired by seed; same training subset). Let gbar(f) be the seed mean.
#   A size is "CNN ahead" if gap(f,s) > 0 for EVERY seed and gbar(f) >= +0.005; "k-mer ahead" if gap(f,s) < 0 for every seed and gbar(f) <= -0.005; otherwise "tie".
#   H1 (crossover: the CNN edge needs data): "k-mer ahead" or "tie" at BOTH 1% and 3%, and "CNN ahead" at 100%. The crossover size is the smallest size from which the CNN stays "CNN ahead"
#      at all larger sizes in the grid (a bracket between two grid points, not an estimate).
#   H0a (no CNN advantage here): not "CNN ahead" at 100%.
#   H0b (edge at every size): "CNN ahead" at every size including 1% and 3%.
#   Anything else (e.g. CNN ahead at 3% but tie at 1%): reported as "partial", with the table.
#   Applied identically to AttnCNN-128 (second row) and to each filter count (secondary, no rule): the smallest filter count whose 100% gap is "CNN ahead".
#   Saturation (descriptive, no rule on the claim): AUROC gain from 30% to 100% per model family; a gain above +0.005 is reported as "still rising".
#   Limitations stated in advance: 3-5 seeds (a range over seeds from so few runs is a rough indication, shown as min-max, not a CI), one biosample, one test split of four chromosomes,
#   fixed CNN learning rate, 2-configuration XGBoost search per size, nested class-stratified subsampling, favourable full validation set at small sizes. A failure of H1 does not say CNNs
#   cannot beat k-mers at some data size; a pass does not say why. No claim about motifs or about other biosamples.
# No pretrained language models.
