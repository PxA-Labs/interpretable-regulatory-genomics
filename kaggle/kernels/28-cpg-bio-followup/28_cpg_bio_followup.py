# %% [markdown]
# # 28 - Is the CpG gradient across cCRE classes a chromatin-state effect? Methylation, TF occupancy and motif add-ins (experiment W4.3)
#
# Notebook 12: XGBoost 4-mer SHAP shows a CpG gradient (share of |SHAP| on CG-containing 4-mers PLS 0.37-0.42 > pELS 0.30-0.34 > dELS 0.27-0.29).
# Open question: does the gradient reflect biology measured outside the sequence, or the way the labels are defined?
# Data (verified through the ENCODE API, see docs/data/w43_sources.md): K562 and GM12878 whole-genome bisulfite (ENCSR765JPC, ENCSR890UQO;
# gemBS CpG calls, GRCh38, 2 replicates each) and 14-15 TF ChIP-seq optimal-IDR peak sets per biosample. Windows: the 1 kb windows of the
# GC-matched v2.1 tables (notebook 02 output), all classes (PLS, pELS, dELS, background), all splits for descriptive parts, the canonical test
# chromosomes for model parts. No GPU is used (CPU kernel, internet on to fetch ENCODE files; no secrets).
#
# CIRCULARITY (stated before any result): PLS requires a DNase site, TSS proximity and high H3K4me3; H3K4me3 sits at unmethylated CpG-rich sites
# (background knowledge, not verified here). So low methylation and high CpG content at PLS windows can follow from the label definition, and
# DNase openness also drives ChIP peak calling. A result consistent with "the gradient tracks unmethylated CpG-rich chromatin" cannot separate
# label definition from regulatory biology. Only a result AGAINST it would be informative about the circularity. SHAP explains the model, not the cell.
#
# Window methylation M = reads-weighted mean (sum of coverage*pct/100 over sum of coverage) of all CpG calls (both strands, both replicates pooled)
# in [start, end). A window is "covered" if it has >= 10 reads and >= 3 CpG calls; uncovered windows are dropped from methylation analyses and the
# fraction dropped is reported. CpG o/e and GC are computed from the window sequence (as in notebook 12). "Matched" = reweighting background
# windows to the class composition over 10 CpG-o/e deciles x 5 GC quintiles (cells computed on the biosample's pooled windows).
#
# PRECOMMITTED READING (written before any run). Four parts, K562 and GM12878 evaluated separately; gap = class mean minus matched-background mean.
#  H1 (methylation parallels the gradient): in BOTH biosamples, gap_M(PLS) <= -0.15 with the 95% window-bootstrap interval entirely below 0, AND
#     gap_M(PLS) - gap_M(dELS) < 0 with its interval entirely below 0 (PLS more depleted than dELS). H0: neither biosample satisfies both. Mixed otherwise.
#     A pass is the expected consequence of the label definition (circularity above) and is NOT independent evidence of mechanism.
#  H2 (methylation adds to composition): per biosample and class vs background on the GC+CpG-matched, covered test windows, AUROC of XGBoost on
#     [GC, CpG o/e, M] minus AUROC on [GC, CpG o/e], 3 seeds averaged, 95% test-window bootstrap. Pass for a class if gain >= 0.05 with the interval
#     above 0 in both biosamples. Reported for PLS, pELS, dELS; the rule is applied to PLS and dELS separately.
#  H3 (TF occupancy follows the gradient): occupancy = a window overlaps an IDR peak of the TF. Ratio R_c = occupancy(class c) / occupancy of
#     matched background (same reweighting). Per biosample, a TF "follows the gradient" if R_PLS >= R_pELS >= R_dELS. Gradient claimed if >= 2/3 of the
#     TFs with data follow it in BOTH biosamples. Reported also: ratios with 95% bootstrap intervals; the number of TFs with R_dELS > 1 (CI above 1).
#  H4 (motif add-ins for dELS): features = max log-odds score over both strands of the JASPAR matrix of each listed TF having an exact-name matrix
#     (highest information content if several). Gain = AUROC([GC, CpG o/e] + real motif scores) - AUROC([GC, CpG o/e]) for dELS vs background on the
#     GC+CpG-matched test windows (all windows, covered or not), 3 seeds. CONTROL: the same number of matrices with positions permuted (same column
#     composition, same information content, motif order destroyed), 2 permutation sets. Pass if real gain >= 0.02 with interval above 0 in BOTH
#     biosamples AND real gain minus mean control gain > 0 with interval above 0 in both. Also reported (no rule): PLS and pELS.
#  Limitations stated in advance: ChIP experiments come from different labs and antibodies (occupancy rates are not comparable across TFs); IDR peaks are
#  biased toward open chromatin (so toward the labels); a window is 1 kb and a peak of ~200-600 bp counts as overlap; WGBS coverage is uneven in
#  GC-rich windows; my selection of 16 TFs is not exhaustive; bootstrap intervals resample test or pooled windows and do not carry model-training or
#  matched-cell variance; XGBoost has fixed untuned parameters (400 trees max, depth 4, early stopping on the validation chromosomes). No T-cell analysis
#  (no verified T-cell WGBS). No pretrained language models.
