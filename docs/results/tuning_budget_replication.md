# Tuning-budget replication: does the GM12878 result of notebook 23 repeat on K562 and T cell? (notebook 33, W2.4 replication)

Runs `20261205_irg-33-k562-tuning-budget-replication` (Kaggle `irg-33-tuning-budget-replication` v2, Tesla T4, 8,633 s) and `20261205_irg-33-tcell-tuning-budget-replication` (`irg-33-tuning-budget-replication-tcell` v2, Tesla T4, 6,133 s). Timing smokes (v1 of each kernel, 430 s and 348 s by the script's own timer, about 459 s and 373 s wall-clock including start-up, 2 trials per family) are not results. Protocol: the notebook-23 random search in its final state, with the same search spaces, the same sampler seeds and the same trial seeds, so trial *i* of a family has the same configuration and training seed in every biosample; only the data differ. Two families: **xgb** (6-mer frequencies, 8 hyper-parameters, cap 1,500 trees, patience 40) and **cnn_conv** (depth 1-3, filters 32-256, kernel 7-31, dilation 1-4, pooling, batchnorm, dropout, lr, weight decay; max 12 epochs, patience 3). 64 trials per family per biosample (all reached; the wall-clock guards of 9,000 s and 7,000 s were not hit). Selection on validation AUROC only; test chromosomes scored once after the search. Splits: K562 81,079 / 17,538 / 15,863 train / val / test windows (matched test set 9,940); T cell 59,568 / 13,190 / 12,422 (matched 6,514).

## Design choices made before running (header of the notebook, committed before any full run)
- **D1** cnn_attn omitted (it reached only 36 of 64 trials under the guard in notebook 23). The attention result of notebook 23 (+0.025 at N = 32) is therefore **not replicated**; nothing here speaks to it.
- **D2** Schedule `[xgb_i, cnn_conv_i]` for i < 32, then 32 <= i < 64, under a per-kernel guard. N_MAX = 64 (unchanged from notebook 23) was reached in both biosamples, so no reduction to 32 was needed; the first cost estimate (about 4.5 GPU-h for both) was within the 6 GPU-h ceiling.
- **D3** Output files carry a biosample prefix. **D4** The precommitted rule says "BOTH CNN families"; with one family it is applied to cnn_conv alone. This is weaker than the notebook-23 H0 condition.
- One separate run per biosample (two kernels with identical code except the biosample and guard lines).

## Precommitted rule applied (GC+CpG-matched test AUROC, gap = cnn_conv minus XGBoost at N_MAX = 64)
| Biosample | selected CNN trial val / matched test | selected XGB trial val / matched test | gap (matched) | 95% CI | expected gap at N=1 (mean over orders) | rule outcome | GM12878 pattern |
|:--|:--|:--|--:|:--|--:|:--|:--|
| K562 | 0.8925 / 0.8127 (trial 39) | 0.8788 / 0.7703 (trial 23) | +0.042 | [+0.035, +0.050] | -0.042 | **H0** | reproduced |
| T cell | 0.9133 / 0.7861 (trial 39) | 0.8984 / 0.7442 (trial 37) | +0.042 | [+0.033, +0.051] | -0.040 | **H0** | reproduced |
| GM12878 (notebook 23, for reference) | 0.8763 / 0.8066 (trial 39) | 0.8493 / 0.7558 (trial 30) | +0.051 | [+0.044, +0.058] | -0.028 | H0 | |

The interval excludes 0 on the positive side in both new biosamples, so by the precommitted wording the GM12878 pattern ("gap does not close, H0") is **reproduced in K562 and in T cell**, for the cnn_conv family. The intervals are from test-window resampling only (500 replicates) with the selected trials fixed. The same conv configuration (depth 3, 128 filters, kernel 15, dilation 4, pool 4, batchnorm, dropout 0.28, lr 0.004, weight decay 0.08) was selected by validation in all three biosamples; this is partly an artefact of the shared configuration pool (the same 64 configurations were tried in every biosample), but it is also a sign that the preference for this region of the space is not specific to GM12878. The "gap shrank by more than half" clause for "mixed" does not apply: the signed gap at N = 1 is negative and grows towards positive values, so there is no shrinkage to evaluate.

Gap on the full (unmatched) test set at N = 64: K562 +0.014 [+0.010, +0.018]; T cell +0.018 [+0.014, +0.021]; GM12878 +0.024 [+0.019, +0.028]. The gaps are about 2-3 times larger on the GC+CpG-matched set than on the full set in every biosample.

## Gap vs budget (GC+CpG-matched test AUROC, expected over 2,000 random search orders)
| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| K562 XGBoost | 0.762 | 0.764 | 0.766 | 0.767 | 0.767 | 0.768 | 0.770 |
| K562 cnn_conv | 0.720 | 0.750 | 0.770 | 0.784 | 0.792 | 0.800 | 0.813 |
| K562 gap | -0.042 | -0.014 | +0.005 | +0.017 | +0.024 | +0.031 | +0.042 |
| T cell XGBoost | 0.736 | 0.738 | 0.739 | 0.740 | 0.741 | 0.743 | 0.744 |
| T cell cnn_conv | 0.696 | 0.728 | 0.754 | 0.770 | 0.776 | 0.780 | 0.786 |
| T cell gap | -0.040 | -0.010 | +0.015 | +0.029 | +0.035 | +0.037 | +0.042 |
| GM12878 gap (nb 23) | -0.028 | 0.000 | +0.019 | +0.032 | +0.041 | +0.046 | +0.051 |

In all three biosamples the gap is negative at N = 1 (a single random CNN configuration is worse than a single random XGBoost configuration), is about 0 at N = 2 (K562 -0.014, T cell -0.010, GM12878 0.000), is positive from N = 4 and keeps growing to N = 64. The sign change is therefore also reproduced. Expected best validation AUROC: XGBoost K562 0.872 (N=1) to 0.879 (N=64), T cell 0.893 to 0.898; cnn_conv K562 0.846 to 0.893, T cell 0.874 to 0.913. XGBoost is nearly insensitive to the search (10-90% range of validation AUROC at N = 1: K562 0.868-0.877, T cell 0.889-0.897) and flattens after about 8 trials. The CNN curves are still rising at N = 64 (K562 +0.013 from N = 32 to 64, T cell +0.006), so the tuned CNN level is not located and the gap is likely a lower bound at this protocol, as in notebook 23.

Differences between biosamples. Failed or weak CNN trials (validation AUROC below 0.8): K562 2 of 64 (one stuck at 0.5 after 4 epochs), T cell 0 of 64, GM12878 13 of 64; so the "random CNN is worse" effect at N = 1 is smaller in the new biosamples in terms of failures, while the expected N = 1 gap is of similar size (-0.040 to -0.042 vs -0.028; the GM12878 value is the smallest in magnitude). The XGBoost trial cap of 1,500 trees was reached (iterations >= 1,490) by 13 (K562), 14 (T cell) and 19 (GM12878) of 64 trials; the validation-selected XGBoost trials stopped earlier (1,188 and 1,263 iterations), unlike GM12878 (1,489), so the cap is less likely to have limited the best XGBoost here than in notebook 23. Whether the XGBoost deficit would shrink with a larger cap or other features was not tested.

## Compute is not equal at equal N
Seconds in the observed order: K562 64 XGBoost trials 2,199 s, 64 cnn_conv trials 6,395 s (medians 34 s and 57 s); T cell 1,734 s and 4,370 s (medians 27 s and 44 s). The first 16 CNN trials took 1,914 s (K562) and 1,406 s (T cell), less than the 2,199 s and 1,734 s of all 64 XGBoost trials; at N = 16 the expected CNN curve is above the expected XGBoost curve at N = 64 on matched test (K562 0.792 vs 0.770; T cell 0.776 vs 0.744) and on validation (0.884 vs 0.879; 0.908 vs 0.898). So the conclusion does not rest on trial count alone (an observed-order time compared against expected-order curves; indicative only). Seconds are from a shared GPU. XGBoost ran on the same GPU.

## What this shows
- For the one CNN family replicated (cnn_conv) and with single-seed models, the notebook-23 result is reproduced in both of the other two biosamples: the validation-selected CNN is +0.042 matched-set AUROC above the validation-selected XGBoost at 64 trials each, with intervals excluding 0, and the gap changes sign from negative (N = 1) to positive (N >= 4). Together with GM12878 this covers all three biosamples of the project for this family.
- The effect size is similar across the three biosamples (+0.042, +0.042, +0.051), but no test of equality across biosamples was done and the test sets differ in size and composition; do not read the ordering as established.

## What this does not show
- **cnn_attn was not run** (D1); the attention-family part of the notebook-23 result and the "both families" condition of the original rule are not tested here (D4).
- **Single models, one seed per trial**; the gain over 6-mer XGBoost is not shown to survive seed ensembles or other tuned baselines (a stronger tuned feature set, longer XGBoost cap).
- **Why the CNN wins is untested** (local context, composition not captured by 6-mers, or both); the GC+CpG-matched gap is larger than the full-set gap, which shows the matched set is where the models differ most, not what the CNN uses. Notebook 14 localised the earlier edge to local context for the old CNNs only.
- **Winner's curse on validation**: the selected trial's validation AUROC is the maximum of 64; the reported test gaps use test data not used for selection, but the selection among 64 CNN configurations (versus 64 XGBoost configurations) is of the same size on both sides.
- Search-order spread columns in `*_budget_curves.csv` shrink to zero at N = pool by construction and are not uncertainty at large N. Training noise is inside the search-order spread, not separated from it.
- Same configuration pool and trial seeds in every biosample: the replication is of the protocol, not of independent random searches.
- T cell has the smallest matched test set (6,514 windows) and the widest relative interval.

## Files
`k562_*` and `tcell_*` `budget_curves.csv`, `gap_curves.csv`, `final_gap.csv`, `trials.csv` (per-trial validation and test AUROC, epochs, seconds, configuration) and `protocol.json` in `experiments/runs/20261205_irg-33-{k562,tcell}-tuning-budget-replication/results/`; timing smokes in `experiments/runs/20261204_irg-33-{k562,tcell}-smoke/`. Best-per-family models (validation-selected over the 64 trials, names `k562_*` and `tcell_*`) are in the Kaggle kernel outputs; they were pushed to the public Hugging Face repo `PxALabs/irg-tuning-budget` on 2026-12-05 by kernel `irg-33b-push-tuning-budget-replication-to-hf` (20 files: `models/{k562,tcell}_*` and `results/{k562,tcell}_*`). Read-back of the file list was checked; hashes were not compared against the Kaggle outputs; `MANIFEST.sha256` was extended afterwards using the Hub's own SHA-256 metadata and small-file downloads.

GPU hours: about 4.33 for the track (K562 9,092 s + T cell 6,506 s of script wall-clock, smokes included; ceiling 6); this is builder wall-clock accounting, not the Kaggle quota-page figure. Queue time behind other sessions is not counted.
