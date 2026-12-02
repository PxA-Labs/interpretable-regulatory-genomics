# %% [markdown]
# # 21 - Shortcut-reliance score (SRS) and strictness curve (W2.2)
#
# Question: can a single number say how much of a model's AUROC on the benchmark is carried by sequence composition and repeat content
# rather than by something that survives matching? Definition, per model and biosample (test chromosomes chr19-22):
#   SRS = (AUROC_random - AUROC_matched) / (AUROC_random - 0.5)
# AUROC_random is the AUROC on the whole test set (the benchmark's negatives are already GC-matched at curation, so "random" means
# "no further matching"). AUROC_matched is the AUROC on a subset with equal positives and negatives in every joint quantile cell of the
# matching covariates (same procedure as notebooks 05/06/08). SRS = 0: matching costs nothing; SRS = 1: all signal above chance is gone.
# SRS is undefined when AUROC_random is close to 0.5; all models here are far from it (about 0.84-0.89 on the full set).
# No model is trained and no GPU is used: this analysis re-uses the per-window test predictions of the 75 saved models and the
# composition logistic regression `comp3_lr` written by notebook 13 (kernel output of irg-13-wave1-uncertainty).
#
# Sweep: matching covariates (GC, CpG obs/exp) = "gccpg"; plus repeat fraction = "gccpgrep"; plus mean Umap k24 mappability = "gccpgrepmap";
# each at 4, 8 and 16 quantile bins per covariate (cells 16 / 64 / 256 for two covariates, up to 65,536 for four). Fine bins get sparse: for every
# set we report matched pairs, the fraction of positives retained and the number of non-empty cells.
# Residual confounding = AUROC of the composition-only model `comp3_lr` (GC, CpG, repeat fraction; trained on the train split) on the same set;
# we also report the AUROC of each raw covariate. The strictness curve plots model AUROC against this residual confounding across the sweep.
# Independent control (NOT used in the SRS above): sets matched on mappability alone (8 bins) and on repeat fraction alone (8 bins).
# Mappability source: UCSC hg38 hoffmanMappability k24.Umap.MultiTrackMappability.bw (verified reachable with HTTP range requests, 2.03 GB, mean over
# each 1 kb window times the covered fraction). If it cannot be read inside the kernel, the mappability constraint and mappability control are dropped
# and the repeat-only set is the independent control; the run log and write-up say which happened.
# Uncertainty: 95% window bootstrap (500 resamples of the test windows, the matched subset being the resampled windows inside the fixed matched
# mask) for family-level (seed-ensemble) SRS; and for rank statistics, windows are resampled and the statistic recomputed over the 20 seed-level models.
# Matching seed variability: 5 matching seeds, SD reported. Models: xgb_wide, xgb_tuned, shallow_cnn, attn_cnn (5 seeds each = 20 models), comp3_lr as a
# composition-only reference (not ranked).
#
# PRECOMMITTED PASS/FAIL RULES (written before any run; refinement of W2.2 in docs/research/novelty_and_next_experiments.md)
#  PRIMARY SPEC = gccpg at 8 bins (8x8), as in notebooks 05/06/08/13.
#  V1 (validity of the strictness axis): the composition-only AUROC falls with strictness, resid(full) > resid(gccpg 8x8) > resid(gccpgrep 8x8) in all three
#      biosamples. If V1 fails, SRS is not interpretable as "less confounding" and R1/R2 are reported but not read as support.
#  R1 (rank stability): Kendall tau-b between biosamples of the ranking of the 20 models by matched AUROC (primary spec), for each of the 3 biosample
#      pairs, is at least 0.7. Pass only if all 3 pairs reach 0.7. Also reported: the same for SRS ranking, for random-set AUROC ranking
#      (reference), for the 4 family means, and bootstrap 95% intervals. n = 20 models in 4 families of 5 seeds, so the taus mostly measure whether
#      the family order is the same across biosamples; the write-up says so.
#  R2 (independent control): Spearman rho between SRS(primary spec) and SRS on the independent control set (SRS_ctrl = (AUROC_random - AUROC_ctrl)
#      / (AUROC_random - 0.5), control = mappability-matched, 8 bins; fallback repeat-matched if mappability is unavailable), across the 20 models,
#      is at least 0.7 in each of the 3 biosamples (and a window-bootstrap interval is reported). A fixed offset or a slope far from 1 is reported, not hidden.
#  Sparsity: a set with fewer than 1,000 matched pairs is flagged "sparse" and is not used for any pass/fail decision.
#  VERDICT: H1 (SRS is a usable protocol: V1 and R1 and R2 all pass) / H0 (otherwise). A partial outcome is reported with which rule failed. All numbers are
#  reported whatever the verdict; a null or negative result is the result.
# Caveats fixed in advance: the benchmark is annotation-defined (cCRE) and test-only on four chromosomes; "matching" removes only what is matched, so a
# low SRS is not proof of no shortcut, and mappability/repeat/GC/CpG are correlated, so the control is independent of the matching but not of the
# underlying sequence composition.
