# Shortcut-reliance score and strictness curve (W2.2, notebook 21)

Run `20261203_irg-21-shortcut-reliance` (Kaggle v3, CPU only, 428 s, 0 GPU-hours). No model was trained or re-scored: the analysis uses the per-window test predictions (chr19-22) of the 75 saved models plus the composition logistic regression `comp3_lr` written by notebook 13. Hypotheses and pass/fail rules are in the notebook header and were written before any run. All numbers below are read from `experiments/runs/20261203_irg-21-shortcut-reliance/results/`.

**Verdict under the precommitted rules: H0.** The strictness axis is valid (V1 passes), but model-rank stability across biosamples (R1) and prediction of the drop on an independent control (R2) both fail. SRS, as defined here, is computable and reproducible, but on this benchmark it does not give a stable model ranking, and my control was too weak to test its predictive claim well (see "Limits").

## Definition and sets
SRS = (AUROC_random - AUROC_matched) / (AUROC_random - 0.5). "Random" is the whole test set; the curated negatives are already GC-matched, so it is not a naive baseline (the composition-only model `comp3_lr`, which uses GC, CpG obs/exp and repeat fraction, still reaches AUROC 0.82 / 0.76 / 0.74 on it for T cell / K562 / GM12878). Matched sets have equal positives and negatives in every joint quantile cell (notebook 08 procedure) of GC and CpG obs/exp ("gccpg"), plus repeat fraction ("gccpgrep"), plus mean Umap k24 mappability ("gccpgrepmap"), at 4, 8 and 16 bins per covariate. Primary spec: gccpg 8x8.

Mappability source: UCSC `hg38/hoffmanMappability/k24.Umap.MultiTrackMappability.bw` (HTTP 200, 2,028,863,031 bytes, range requests supported when I checked from my machine). Inside Kaggle, `pyBigWig` could not open the URL remotely ("Unknown error during file opening"), so the kernel downloaded the file to its scratch `/tmp` and read it locally; mappability per window = mean score times covered fraction. Mean window mappability 0.953 / 0.938 / 0.930; windows below 0.5: 899 / 1,233 / 1,308 (T cell / K562 / GM12878). The mappability constraint and control were therefore kept (nothing dropped). Coordinates were assumed to be 0-based hg38 positions; all chromosomes were found in the file.

## Matched-pair counts (fine bins get sparse)
Positives retained and pairs (one matching seed; seed SD of SRS is at most 0.008 over 5 matching seeds in every set):

| set | T cell pairs | K562 pairs | GM12878 pairs | GM12878 positives retained | GM12878 non-empty cells / cells |
|:--|--:|--:|--:|--:|--:|
| full (unmatched) | 6,211 | 7,931 | 8,300 | 1.00 | - |
| gccpg 4 / 8 / 16 | 3,342 / 3,257 / 3,207 | 5,064 / 4,970 / 4,826 | 5,865 / 5,637 / 5,477 | 0.71 / 0.68 / 0.66 | 16/16, 62/64, 223/256 |
| gccpgrep 4 / 8 / 16 | 3,210 / 2,964 / 2,486 | 4,823 / 4,529 / 3,888 | 5,316 / 4,990 / 4,208 | 0.64 / 0.60 / 0.51 | 61/64, 345/512, 1,577/4,096 |
| gccpgrepmap 4 / 8 / 16 | 3,047 / 2,398 / **972** | 4,507 / 3,751 / 1,703 | 5,010 / 4,159 / 1,750 | 0.60 / 0.50 / 0.21 | 218/256, 1,375/4,096, 1,491/65,536 |
| ctrl: repeat only, 8 bins | 5,131 | 6,778 | 7,042 | 0.85 | 7/8 |
| ctrl: mappability only, 8 bins | 5,069 | 6,437 | 6,646 | 0.80 | 8/8 |

Only T cell gccpgrepmap 16 falls under the 1,000-pair threshold (flagged sparse, excluded from the strictness-curve fit and from any decision). Matching keeps 50-70% of positives in the usual specs, so the matched positives are a selected subset; a drop in AUROC could partly reflect which positives survive, not only confounding removed (not separated here).

## SRS by family (seed-ensemble AUROC; 95% window-bootstrap interval, B = 500)

Primary spec gccpg 8x8:

| biosample | AUROC random -> matched (xgb_wide) | xgb_wide | xgb_tuned | ShallowCNN | AttnCNN | comp3_lr |
|:--|:--|--:|--:|--:|--:|--:|
| T cell | 0.894 -> 0.749 | 0.368 [0.346, 0.394] | 0.371 [0.348, 0.396] | 0.379 [0.356, 0.403] | 0.346 [0.324, 0.369] | 0.767 |
| K562 | 0.874 -> 0.776 | 0.263 [0.248, 0.277] | 0.271 [0.255, 0.285] | 0.264 [0.249, 0.278] | 0.291 [0.275, 0.307] | 0.761 |
| GM12878 | 0.848 -> 0.760 | 0.252 [0.238, 0.268] | 0.261 [0.246, 0.277] | 0.231 [0.217, 0.247] | 0.223 [0.209, 0.237] | 0.612 |

Reading: about a quarter to a third (T cell: more than a third) of each sequence model's above-chance AUROC disappears when GC and CpG are matched at 8x8. The composition-only reference loses 0.61-0.77 of its. Differences between model families are small (at most 0.03-0.04) and their order is not consistent across biosamples (AttnCNN lowest SRS in T cell and GM12878, highest in K562). The window-bootstrap intervals cover test-sampling noise only, not training-seed variance (within a family, seed SRS spans for example 0.33-0.45 for AttnCNN in T cell, `srs_models.csv`).

Strictness: SRS generally rises with granularity (4 to 8 to 16 bins) and with added constraints (gccpg to gccpgrep to gccpgrepmap) in all three biosamples. Exceptions in `srs_family.csv`: at gccpgrepmap 16 in T cell (the set flagged sparse, 972 pairs) SRS is lower than at gccpgrepmap 8 for xgb_wide, xgb_tuned and attn_cnn, and for xgb_wide and attn_cnn it is also below gccpgrep 16 (xgb_wide 0.443 vs 0.449); in K562 attn_cnn SRS is flat to slightly lower from gccpgrepmap 8 to 16 (0.383 to 0.381, not flagged sparse). So the trend is not strictly monotonic. Example (xgb_wide, GM12878): gccpg 4/8/16 = 0.219 / 0.252 / 0.269; gccpgrep 4/8/16 = 0.284 / 0.338 / 0.366; gccpgrepmap 4/8/16 = 0.322 / 0.389 / 0.407. T cell xgb_wide reaches 0.459 at gccpgrepmap 8.

## Strictness curve (AUROC against residual confounding)
Figure: `experiments/runs/20261203_irg-21-shortcut-reliance/results/strictness_curve.png`. Residual confounding = `comp3_lr` AUROC on the same set:

| set | T cell | K562 | GM12878 |
|:--|--:|--:|--:|
| full | 0.822 | 0.763 | 0.740 |
| gccpg 8 | 0.575 | 0.563 | 0.593 |
| gccpgrep 8 | 0.526 | 0.516 | 0.516 |
| gccpgrep 16 | 0.506 | 0.504 | 0.506 |

**V1 passes**: resid(full) > resid(gccpg 8) > resid(gccpgrep 8) in all three biosamples. Raw covariates show what the GC/CpG sets still leave: on gccpg sets mappability AUROC is about 0.63 (T cell and GM12878 checked: 0.63-0.64) and repeat fraction about 0.41-0.43 (inverted; cCREs are repeat-depleted), while GC and CpG are near 0.5; the repeat and mappability constraints bring those to about 0.50.

At the strictest sets the models still score well above chance: at gccpgrep 16 (resid about 0.505) xgb_wide 0.717 / 0.745 / 0.721, ShallowCNN 0.707 / 0.749 / 0.737, AttnCNN 0.733 / 0.735 / 0.742 (T cell / K562 / GM12878). Linear fits across the sweep (`strictness_curve_fits.csv`, slopes 0.50-0.59 per unit of residual AUROC) give an AUROC at residual 0.5 of 0.70-0.74, consistent with these observed values. That is a statement about linear composition (`comp3_lr` is a three-feature logistic regression); non-linear composition not captured by the three covariates could remain.

## R1: rank stability across biosamples (primary spec, 20 seed-level models)
Kendall tau-b between biosamples of the ranking of the 20 models by matched AUROC: T cell-K562 +0.105 [-0.16, +0.25], T cell-GM12878 -0.095 [-0.25, +0.19], K562-GM12878 -0.063 [-0.28, +0.21]. Threshold 0.7 for all pairs: **fails**, with no pair close. For reference, ranking by the unmatched (random-set) AUROC gives +0.221, -0.032, -0.011 and ranking by SRS gives 0.000, -0.063, +0.011, so matching did not destroy a stable ranking; there was none to begin with. Across the sweep, the tau for matched AUROC ranges from -0.14 to +0.18 (`rank_stability_by_spec.csv`). Family means (n = 4): -0.667 to +0.333 for matched AUROC. Interpretation: the model families are close and their order differs by biosample (consistent with notebook 13), and within a family the 5 seeds are near-ties that add noise to the ranks; 20 models cannot be ranked by one set of test chromosomes. The test says SRS-matched evaluation does not fix this, not that matching is wrong.

## R2: SRS predicts the drop on an independent control
Control = mappability-matched, 8 bins, not used in the SRS sets. Spearman rho between SRS(gccpg 8) and SRS_ctrl across the 20 models: T cell +0.09, K562 +0.17, GM12878 +0.81 (bootstrap 95% interval [0.06, 0.86]). Threshold 0.7 in all three: **fails** (passes in one biosample only). Repeat-matched as control: -0.14, -0.08, +0.84. Other specs against the mappability control give the same pattern (GM12878 0.75-0.91; T cell and K562 -0.01 to +0.34).

The control SRS is tiny: mean 0.014 (T cell), 0.027 (K562), 0.043 (GM12878), and the slope of SRS_ctrl on SRS is 0.03, -0.01, 0.14. The reason is visible in the table above: matching on mappability or repeats alone leaves `comp3_lr` at AUROC 0.72-0.82 (CpG obs/exp AUROC about 0.65-0.77 stays), so the control set is nearly as confounded as the unmatched set and there is little drop to predict. The GM12878 correlation may reflect the same family structure that drives its seed ordering (xgb families higher on both axes), not a general predictive relation. **I would not call this a clean test of R2; it is a weak control and the precommitted pass criterion failed on it.** A better independent control would hold out a confounder that is itself strongly shortcut-like (for example matching on CpG alone, with GC and repeats as the matched SRS covariates), or an external dataset; neither was run.

## What this does and does not show
- Supported: GC+CpG matching removes a substantial but not dominant share of AUROC (SRS about 0.22-0.38 at 8x8, rising to 0.34-0.47 with repeat and mappability constraints), and the strictness axis works (V1). Residual composition is close to 0.5 at the strictest sets yet models retain AUROC 0.71-0.75.
- Not supported: SRS as a stable model-ranking tool across biosamples (R1), or a validated predictor of the drop under another shift (R2, weak control). The pre-registered claim that the protocol contribution of W2.2 holds is therefore **not established** here.
- Not tested: nonlinear composition models beyond `comp3_lr`, other biosamples, other test chromosomes, training-seed variance in the intervals, the effect of positives selected by matching.
- SRS differences between the four model families are small relative to the seed spread inside a family; do not rank architectures by it from this run.

## Reproduce
`kaggle/kernels/21-shortcut-reliance/` (source `.py`, built `.ipynb`, `kernel-metadata.json`; kernel sources `irg-02-package-dataset` and `irg-13-wave1-uncertainty`, internet on for the mappability download, no accelerator). Window-level mappability (`mappability_k24.csv`, about 3 MB, 44,885 rows) is a derived table and is committed under `experiments/runs/20261203_irg-21-shortcut-reliance/results/`. Source: UCSC hg38 hoffmanMappability k24.Umap.MultiTrackMappability.bw (https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/k24.Umap.MultiTrackMappability.bw), also recorded in `run.yaml`; no data-sources doc on this branch lists it.
