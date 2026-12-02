# %% [markdown]
# # 25 - Does evolutionary constraint (phyloP) add to k-mers, and does CNN attribution sit on conserved non-CpG bases? (experiment W3.2)
#
# Inputs. Notebook 25a (kernel irg-25a-fetch-phylop) queried UCSC phyloP bigWigs remotely (never downloaded) for each 1 kb window (hg38 = GRCh38 coordinates):
#   phyloP 100-way vertebrates (primary, all fetched windows), phyloP 30-way and Zoonomia 241-way mammals (test-chromosome windows only; sensitivity).
# Fetched windows: every validation and test window (chr15-22) plus a seeded random subsample of training windows per biosample (size in 25a's protocol.json).
# Everything here is trained on that SAME training subsample (so the k-mer baseline is weaker than in notebooks 07-15; only paired differences are interpreted).
# Sign of phyloP is kept (positive = constraint, negative = faster than neutral). Conservation is NEVER a label: it is a feature (Q1) or an evaluation covariate (Q2).
# Thresholds ("conserved") are fitted on TRAINING-chromosome windows only, from the pooled non-CpG base distribution, without using labels.
#
# Q1 (does constraint add to k-mers?). XGBoost, 3 seeds (0-2), notebook-11 selected configuration per biosample, validation early stopping, cap 2,000 trees:
#   A = 6-mer frequencies (4,096)                      B = A + conservation summaries (phyloP 100-way; listed in the code)
#   C = composition (GC, CpG o/e, repeat fraction)     D = C + the same conservation summaries (does constraint add to composition?)
#   E = A + alignment NaN fraction + repeat fraction (no phyloP values; control for alignment coverage and repeat content)
# Evaluation: gain = AUROC(B) - AUROC(A), seed-averaged probabilities, on class-specific test sets: all test positives of one class (PLS, pELS, dELS)
# against ALL test negatives, GC x CpG o/e matched (8 x 8 quantile bins, equal positives and negatives per cell, notebook-08 procedure), plus the pooled
# GC+CpG matched set. 95% intervals: joint window bootstrap (500 replicates) over the test-window universe, so shared negatives are resampled coherently.
#
# PRECOMMITTED READING (written before any run):
#  H1 (prediction): the conservation gain is largest for dELS and smallest for PLS. Rule: in at least 2 of 3 biosamples, gain(dELS) > 0 with 95% CI excluding 0
#     AND the difference gain(dELS) - gain(PLS) is positive with a 95% CI excluding 0.
#  H0: gain(dELS) - gain(PLS) has a CI that includes 0, or is negative, in at least 2 of 3 biosamples. Anything else is reported as "mixed", with sizes.
#  Secondary (no rule): gain of D over C; gain on the pooled matched set; the ordering PLS/pELS/dELS in each biosample; gain of B over E (is it more than
#     alignment coverage and repeat content?); a CpG-robust variant B' that uses only the non-CpG summaries.
#  Interpretive guard: a positive gain shows that constraint carries information the k-mer model lacks within these matched sets; it does not show causal function.
#     The labels (DNase and histone marks) are not independent of repeat content and mappability, so part of any gain may be an alignment or repeat signal (E controls).
#
# Q2 (is attribution mass enriched at conserved non-CpG bases?). Saved notebook-07 ShallowCNN and AttnCNN (seeds 0-2), test windows of chr19-22 with a valid
#   fetch. Per-base attribution = |gradient x input| summed over the 4 channels, strand-averaged (reverse-complement attribution mapped back to forward
#   coordinates), normalised to sum 1 within the window. Conserved non-CpG base := phyloP100 >= T and not in a reference CG dinucleotide, with
#   T = 90th percentile of the pooled non-CpG phyloP100 distribution over training-subsample windows (label-free). Statistic per window:
#   E = (attribution mass on conserved non-CpG bases) / (fraction of window bases that are conserved non-CpG); windows with no such base are excluded and counted.
#   Null: circular shift of the attribution profile by a random offset in [100, 900) bp, 20 shifts per window (keeps profile shape and autocorrelation,
#   breaks alignment with phyloP). Enrichment ratio R = mean(E_obs) / mean(E_null), window-bootstrap 95% interval.
#  H1q2: for test POSITIVES, R > 1 with the 95% CI excluding 1, for BOTH CNNs, in at least 2 of 3 biosamples. H0q2: otherwise (mixed reported with sizes).
#  Also reported (no rule): R on test negatives; R for conserved CpG bases; R with phyloP 30-way and 241-way (sensitivity to the track).
#  Caveats stated in advance: the shift null does not control local composition (conserved bases correlate with GC and CpG islands); gradient x input is one
#  attribution method with known saturation problems in ReLU/max-pool models; four test chromosomes; training-seed variance not in the intervals; phyloP is a
#  score under a neutral model estimated from alignment, not a measure of function; enrichment shows what the model weights, not what the cell uses.
# No pretrained language models. No external labels.
