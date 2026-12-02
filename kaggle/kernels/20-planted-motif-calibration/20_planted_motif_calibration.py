# %% [markdown]
# # 20 - Can our filter-to-JASPAR matcher recover motifs that we know are there? (W1.3, calibration of notebook 10)
#
# Notebook 10 found that 16 of 3,699 first-layer CNN filters (0.4%) match a JASPAR 2024 motif at BH q < 0.05. That number mixes two things: what the
# models learned, and what the matcher can detect. This experiment measures the second one. Known JASPAR motifs are planted into real
# GC/CpG-matched background windows, a ShallowCNN (notebook-07 definition) is trained to detect the planted windows, and the IDENTICAL matcher of
# notebook 10 is run on its first-layer filters. This kernel (GPU, short) builds the data, trains and extracts the filter PFMs; kernel 20b (CPU) runs
# the matcher and the analysis.
#
# DESIGN (cheaper valid design, chosen before any run)
#  * Synthetic detection task on real backgrounds: negatives are label-0 windows of the GC-matched T-cell table (train/val splits only; test
#    chromosomes unused). A random half of them receives planted motifs and gets label 1, the other half is left untouched. Both halves are random
#    draws from the SAME GC/CpG-matched pool, so composition is matched by construction (the residual composition difference from the inserts is
#    measured and reported). Real cCRE labels are NOT used: real labels contain unknown real motifs and would confound recovery.
#  * Alternative rejected: planting into the real-label task (positives and negatives of notebook 07) and re-training. It costs the same but cannot say
#    which filters are "false positives", because the real signal is unknown. Tomtom was not run: no verified offline MEME suite; comparison with an
#    established matcher is NOT part of this experiment.
#  * Library: 10 JASPAR 2024 CORE vertebrate NR motifs (width 8-16), drawn per seed, greedily chosen so that no two library motifs have mutual matcher
#    score >= 0.6. Each motif is planted INDEPENDENTLY in a positive window with probability RATE (so a window can carry several), at a random
#    non-overlapping position and random strand, with instance bases sampled from the motif probabilities raised to STRENGTH and renormalised
#    (STRENGTH 1.0 = the JASPAR matrix itself; 0.5 = a flattened, weaker version).
#  * Grid: RATE in {1%, 5%, 20%} x STRENGTH in {1.0, 0.5}, plus a NULL condition (RATE 0: labels independent of sequence), 3 seeds (0-2) = 21 models.
#  * Model: ShallowCNN(128 filters, k=15), Adam 1e-3, batch 256, up to 25 epochs, patience 4 on validation AUROC (best-validation weights kept).
#    20,000 train windows (50% planted), 6,000 validation windows. Filter PFMs from the validation windows exactly as in notebook 10
#    (activation > 0.7 x filter max, filters with >= 30 windows kept).
#  * Also saved: counts of the sampled instances (an "oracle" PFM per planted motif, no CNN involved) so that kernel 20b can separate the
#    matcher's own ceiling from whether the CNN learned the motif.
#
# DEFINITIONS (used by kernel 20b). Family(m) = JASPAR motifs whose matcher score against planted motif m is >= 0.8 (includes m). A planted motif
#  is RECOVERED at level q if some filter of that model has q < level against some motif in Family(m). Recovery = fraction of (model, planted
#  motif) pairs recovered, pooled over 3 seeds x 10 motifs. FALSE-POSITIVE rate = fraction of filters (>= 30 windows) of the NULL models with any
#  q < 0.05; off-target rate = fraction of significant filters of planted models whose significant motifs lie wholly outside every Family.
#
# PRECOMMITTED READING (written before any run). The rule is evaluated only on conditions where the CNN demonstrably learned the task
#  (mean validation AUROC >= 0.60); conditions where it did not are reported as "CNN did not learn", not as matcher failures.
#  H1 (the matcher is sensitive; the 0.4% is informative about the models): at RATE 20% / STRENGTH 1.0, recovery at q < 0.05 is >= 50% AND the
#     null-model filter FP rate is <= 5%.
#  H0 (the matcher is insensitive; the 0.4% is mostly a method ceiling): at RATE 20% / STRENGTH 1.0, recovery at q < 0.05 is < 20%.
#  Partial otherwise (20% to 50%, or FP rate > 5%): reported with the numbers; no verdict about notebook 10 beyond "weakly sensitive".
#  Secondary, no rule: recovery vs q level (0.01, 0.05, 0.1, 0.2) and vs RATE and STRENGTH (detection threshold); oracle recovery (matcher on the
#  sampled instances, no CNN) as the matcher's own ceiling; filter-level significant fraction in planted models next to the 0.4% of notebook 10.
#  What the result cannot show: that real regulatory motifs are planted like this (independent, fixed-strength, uniform position, one motif class
#  per window); that a different architecture or real labels behave the same; that Tomtom would do better or worse; anything about which real
#  motifs the notebook-07 models use. A pass says "the matcher can see easy planted motifs", not "the notebook-07 filters contain none".
# Not run (budget/scope): attention CNN, per-base attribution AUPRC, an established matcher, rates below 1%, positional/grammar effects.
# No pretrained language models.
