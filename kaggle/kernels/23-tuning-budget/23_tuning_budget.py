# %% [markdown]
# # 23 - Tuning-budget curves: does the GM12878 CNN edge over XGBoost survive equal tuning budgets? (experiment W2.4)
#
# Weakness 5 of the novelty plan: XGBoost has had two searches (notebooks 09, 11), the CNNs a learning-rate sweep only (07), and no architecture search.
# Here both families get the SAME kind of search: random search over a properly specified space, with budget N = 1, 2, 4, ... trials.
#   * xgb       : max_depth 3-10, learning_rate 0.03-0.3 (log), subsample, colsample_bytree (log), min_child_weight, lambda, alpha, gamma; 6-mer frequencies; cap 1,500 trees, patience 40.
#   * cnn_conv  : conv stack, depth 1-3, filters {32,64,128,256}, kernel {7,11,15,21,31}, dilation {1,2,4} (layers 2-3), pool {2,4}, batchnorm {0,1}, dropout, lr, weight decay.
#                 (depth 1, 128 filters, k 15 contains the notebook-07 ShallowCNN up to the head: global max + mean here.)
#   * cnn_attn  : conv -> pool {2,4,8} -> dilated conv -> 1-2 self-attention blocks, filters {32,64,128}, kernel, heads {2,4,8}, dropout, lr, weight decay.
#                 (contains the notebook-07 AttnCNN as a special case up to the number of blocks.)
# One biosample only, GM12878 (the only one with a CNN edge in notebooks 13-15; 91,717 train / 20,528 val / 16,600 test windows, same split as 07-15).
# Every trial: one training run (seed fixed by trial index), early stopping on VALIDATION AUROC (CNN: max 12 epochs, patience 3; strand-averaged predictions).
# Selection of a trial uses VALIDATION AUROC only. The test chromosomes are scored ONCE, after the whole search has finished, for all trials, and only the
# trial chosen by validation enters any reported test number.
# Expected best validation AUROC vs N: pool of M trials per family (M <= 64), 2,000 random search orders (permutations of the pool); for each N the best-of-first-N
# trial by validation AUROC; its test AUROC (full and GC+CpG matched sets) gives the expected test AUROC and the CNN-minus-XGBoost gap at equal N.
#
# COST CONTROL (budget: 5 GPU-hours for the whole track, smoke + full; this kernel has a hard wall-clock guard TLIM_S = 15,000 s):
# trials run in the order [xgb_i, cnn_conv_i for i<32], [cnn_attn_i for i<32], [xgb_i, cnn_conv_i for 32<=i<64], [cnn_attn_i for 32<=i<64]; no new trial starts if
# elapsed + 300 s > TLIM_S. The pool actually reached is therefore decided by the clock and is REPORTED, not hidden; gaps are only reported for N <= the smaller pool of the two families.
# Per-trial seconds are recorded, so the curves can also be read against compute, not only against trial count.
#
# PRECOMMITTED READING (written before any run):
#  Primary metric: test AUROC on the GC+CpG-matched set, GM12878; gap = CNN family minus XGBoost, each at its validation-selected trial among the first N, N = N_MAX
#  (largest power of two <= both pools, expected >= 16).
#  H1 (gap tends to 0 as budgets equalise): at N_MAX the gap, with 95% test-window bootstrap interval (500 replicates, for the trials selected on the full pool of those N_MAX trials
#     in the observed order), INCLUDES 0 or is negative for BOTH CNN families, and the expected gap over random orders at N_MAX is smaller than at N = 1.
#  H0 (edge survives equal tuning): the interval EXCLUDES 0 on the positive side for BOTH CNN families at N_MAX.
#  Mixed otherwise (one family; or the interval excludes 0 but the gap shrank by more than half from N = 1): reported as "partly", with the sizes.
#  Also reported (no rule): expected best validation AUROC vs N for every family with its 10-90% range over orders; the gap on the full test set; seconds per trial.
#  Interpretation limits stated in advance: ONE biosample; one seed per trial (training noise sits inside the search-order spread, not separated from it); expected-best curves for N near M
#  are computed from a finite pool without replacement, so their spread is understated; equal N is not equal compute (see seconds); XGBoost uses 6-mers, CNNs use raw sequence;
#  the notebook-13 CNN edge was for 3-5 seed ensembles, here single models, so the sizes are not comparable to +0.012/+0.020; a flat gap does not show the search is converged (curves may still be rising at N_MAX).
# No pretrained language models.
