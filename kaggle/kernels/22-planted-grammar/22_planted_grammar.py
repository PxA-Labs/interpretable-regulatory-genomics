# %% [markdown]
# # 22 - Planted grammar on real backgrounds: where does motif-pair grammar beat composition? (experiment W2.3)
#
# Question: when the only label-relevant signal is a *grammar rule* (two motifs at a fixed spacing / orientation), which model families can learn it,
# and at which spacings does a CNN beat XGBoost on k-mer features? Synthetic signal on real DNA: backgrounds are GM12878 GC-matched negative windows
# (notebook 02 tables, same chromosome split), so background composition, GC and repeats are realistic. Implemented in-house (inMOTIFin-style;
# the inMOTIFin package was not verified and is not used). The two motifs are fixed synthetic 8-mers, not real transcription-factor motifs.
#
# DESIGN (fixed before any run)
#  * Window: 500 bp centre crop of the background. Backgrounds containing either motif (or its reverse complement) are dropped.
#  * Positive = motif A then motif B, same strand, gap g bases apart (A end to B start), pair placed at a uniformly random position.
#  * Negative arms, each built on the SAME background as its positive (paired; fresh random position):
#      spacing     : same A and B, same strand, gap drawn uniformly from [0,120] with |gap-g| >= 2 (same motif content; only spacing differs),
#      orientation : same A, B replaced by its reverse complement at gap g (grammar = orientation; k-mer content of the insert differs, caveat),
#      presence    : motifs absent (control: all models must reach ~1, otherwise the models/pipeline are broken).
#  * Grid: spacing arm g in {0,2,4,6,8,12,16,24,32,64,100} x n_train pairs in {500, 3000}; orientation arm g in {0,6,12,32,100} (n=3000);
#    presence arm (n=3000). Val 1000 pairs, test 2000 pairs per cell, backgrounds from the matching split (train/val/test chromosomes).
#  * Models (fixed hyper-parameters, no search; unequal tuning is a stated limitation): ShallowCNN (nb07 architecture; one conv layer, global max pool),
#    AttnCNN (nb07), DilatedCNN (new: 7 residual dilated conv blocks, dilations 1..64), XGBoost on 6-mer frequencies ("xgb_k6"),
#    XGBoost on the three notebook-15 spaced masks ("xgb_spaced"; masks span at most 9 bp), XGBoost on 1-3-mer composition only ("xgb_comp").
#    No reverse-complement averaging (it would blur orientation grammar). Early stopping on validation AUROC. Selected by validation, never test.
#  * Metric: test AUROC; ensemble over seeds; 95% pair-resampling bootstrap (windows, not seeds).
#
# PRECOMMITTED READING (written before any run)
#  Cells "beyond 6 bp" = spacing arm, g in {8,12,16,24,32,64,100}, n_train=3000 (7 cells). Per cell: best CNN (max over the three CNN families by VALIDATION AUROC)
#  minus best XGBoost (max over xgb_k6 / xgb_spaced by VALIDATION AUROC), test AUROC gap with bootstrap CI.
#  H1 (grammar beats k-mers, the CNN wins): gap >= 0.05 with CI lower bound > 0 in at least 6 of the 7 cells.
#  H0 (k-mers suffice): gap < 0.05 in at least 6 of the 7 cells; the claim then is only that k-mers (up to the features used here) suffice at those spacings.
#  Otherwise "mixed": report the map; no summary claim.
#  Validity gates (must hold or the cell/benchmark is not interpretable): (a) xgb_comp test AUROC within 0.5 +- 0.03 in every spacing cell
#  (identical composition by construction; the guard against leakage through background or motif composition); (b) presence-arm AUROC >= 0.95 for the
#  best CNN and the best XGBoost. If (a) fails, no gap from that cell is interpreted.
#  Also reported (no rule): the full map (best-CNN minus best-XGB and every model's AUROC per cell), CNN-vs-n_train effect, orientation arm, which CNN families fail.
#  Interpretation limits stated in advance: synthetic motifs and a single motif pair; XGBoost spaced masks cannot span gaps above ~1 bp by construction, so
#  "k-mers suffice" is a statement about these features only, not about k-mer models with long-range pair features; 2 seeds; fixed (untuned) hyper-parameters;
#  one background source (GM12878 negatives); positive-vs-negative AUROC measures learnability of the rule, not any property of real regulatory DNA.
# No pretrained language models.
