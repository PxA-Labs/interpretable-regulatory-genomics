# %% [markdown]
# # 27 - Does training-time debiasing against GC / CpG help or hurt? (W4.2, supplement)
#
# Background: notebooks 05, 08 and 13 show that GC and CpG o/e carry much of the signal, and that AUROC on a GC+CpG-matched test set is 0.09-0.17 lower
# than on the full test set. Question here: if the composition shortcut is removed at TRAINING time, does composition-controlled performance improve,
# and what does it cost on the full set and per element class (PLS / pELS / dELS vs background)?
# Caveat stated first: CpG richness may be real promoter signal (PLS requires H3K4me3, deposited at unmethylated CpG-rich sites; background knowledge, not
# tested here). Removing it can therefore remove true signal, so the full-set and per-class drops are reported next to the matched-set result.
#
# Arms (same data, split and recipe as notebooks 07-15; biosamples K562 and GM12878; seeds are recorded in protocol.json):
#   baseline : ShallowCNN (notebook-07 architecture) trained as usual.
#   grl      : same CNN plus an adversary on the pooled conv features that predicts the GC bin (8 quantile bins) and the CpG o/e bin (8 bins),
#              behind a gradient-reversal layer (lambda ramped 0 -> 1 over 3 epochs). The adversary sees ALL training windows, so it also pushes against the
#              label-correlated part of composition; this is a known limitation of plain gradient reversal.
#   reweight : per-window weight w = P(y) / P(y | joint GC x CpG bin) on the 8x8 training bins (clipped at 20), making label independent of bin.
#   matched  : training set subsampled to equal positives and negatives in every 8x8 GC x CpG cell (smaller training set).
# XGBoost control (6-mer frequencies, notebook-11 selected configuration, same early-stopping rule): baseline, reweight (sample_weight), matched. Gradient reversal
# has no XGBoost analogue, so the fair control covers two of the three arms only.
# Checkpoint / early-stopping selection for EVERY arm and both families uses AUROC on the GC+CpG-matched VALIDATION subset (not the plain validation set,
# which would re-select for the shortcut). Test chromosomes 19-22 are never used for selection.
#
# PRECOMMITTED READING (written before any run):
#  Primary outcome: ensemble (seed-averaged probability) AUROC on the GC+CpG-matched TEST set, arm minus baseline, 95% window bootstrap (500 replicates).
#  H1 (debiasing helps under composition control): at least one CNN arm has a gain whose interval lower bound is > 0 in BOTH biosamples.
#  H0 (no benefit): no CNN arm has a lower bound > 0 in either biosample.
#  Mixed otherwise (gain in one biosample only), reported as "partly", with the sizes.
#  A gain of that kind that is also matched by the same-arm XGBoost gain is reported as "not CNN-specific" (descriptive, no rule).
#  Also reported, no rule: full-test-set AUROC drop (arm minus baseline) with interval; per-class AUROC vs background on full and matched subsets with intervals;
#  linear-probe R2 of GC and CpG o/e from the CNN pooled features (fitted on validation, scored on test) for baseline vs each arm, as a check that the arm
#  actually removes composition information from the representation; AUROC of a [GC, CpG o/e] logistic regression as the composition-only reference.
#  A full-set drop does not by itself show the arm removed a shortcut: it may also have removed real signal (notably CpG for PLS). A matched-set gain does not show
#  the remaining signal is regulatory, since the labels are annotations (see docs/research/novelty_and_next_experiments.md section 5).
#  Limitations stated in advance: one CNN architecture, few seeds, fixed learning rate (1e-3) and no per-arm tuning, adversary strength not swept, 8x8 bins,
#  four test chromosomes, bootstrap intervals do not include training-seed variance.
# No pretrained language models.
