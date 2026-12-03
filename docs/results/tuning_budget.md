# Tuning-budget curves: does the GM12878 CNN edge survive equal tuning budgets? (notebook 23, W2.4)

Run `20261203_irg-23-tuning-budget` (Kaggle v4, GPU Tesla T4, 14,720 s). Random search for three families on the GM12878 table (91,717 train / 20,528 val / 16,600 test windows, same split as notebooks 07-15): **xgb** (6-mer frequencies, 8 hyper-parameters), **cnn_conv** (conv stack: depth 1-3, filters 32-256, kernel 7-31, dilation 1-4, pooling, batchnorm, dropout, lr, weight decay) and **cnn_attn** (conv, dilated conv, 1-2 self-attention blocks). One training run per trial; CNN at most 12 epochs (patience 3); XGBoost cap 1,500 trees (patience 40, `max_bin` 128). Trials are selected on validation AUROC only; the test chromosomes were scored once, after the search, for all trials, and only validation-selected trials enter the gaps. Budget curves resample 2,000 search orders from each pool. The search order was run under a wall-clock guard: pools reached are **64 (xgb), 64 (cnn_conv), 36 (cnn_attn)**; for cnn_attn the reportable budgets stop at N = 32. The hypothesis and rule are in the notebook header (one amendment, made before any run: the N = 1 comparison uses absolute gap size).

*Amendment note (2026-12-03, added after audit; the precommitted text is unchanged).* A second change was made before any run and was not listed as an amendment at the time: the header committed in f5f6084 gave the cnn_attn pooling choices as {2, 4, 8}; the source commit 27bf65c (before any Kaggle run) changed them to {4, 8}, which is what the final header and the run use. It is a search-space change, not a change to the decision rule, and the H0 outcome here is stated for the {4, 8} space.

## Precommitted rule applied
Primary metric: GC+CpG-matched test AUROC, gap = CNN minus XGBoost at N_MAX, 95% test-window bootstrap (500 replicates) for the trials chosen by validation among the first N_MAX in observed order.

| CNN family | N_MAX | selected CNN trial val / matched test | selected XGB trial val / matched test | gap (matched) | 95% CI | expected gap at N=1 (search-order mean) |
|:--|--:|:--|:--|--:|:--|--:|
| cnn_conv | 64 | 0.8763 / 0.8066 | 0.8493 / 0.7558 | +0.051 | [+0.044, +0.058] | -0.028 |
| cnn_attn | 32 | 0.8590 / 0.7812 | 0.8493 / 0.7558 | +0.025 | [+0.019, +0.031] | -0.042 |

(For cnn_attn the XGBoost selection also uses its first 32 trials; the selected XGBoost trial is the same, trial 30.) Full-test-set gaps are +0.024 [+0.019, +0.028] (cnn_conv) and +0.014 [+0.010, +0.018] (cnn_attn).

**Outcome: H0.** The interval excludes 0 on the positive side for both CNN families. The prediction that the gap tends to 0 as budgets equalise is **not supported** here; the gap grows with budget instead.

## Gap vs budget (GC+CpG-matched test AUROC, expected over random search orders)
| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| XGBoost | 0.747 | 0.749 | 0.751 | 0.752 | 0.753 | 0.755 | 0.756 |
| cnn_conv | 0.719 | 0.750 | 0.771 | 0.785 | 0.794 | 0.801 | 0.807 |
| cnn_attn | 0.705 | 0.742 | 0.760 | 0.771 | 0.778 | 0.781 | n/a (pool 36) |
| gap cnn_conv | -0.028 | 0.000 | +0.020 | +0.033 | +0.041 | +0.046 | +0.051 |
| gap cnn_attn | -0.042 | -0.008 | +0.009 | +0.019 | +0.024 | +0.027 | n/a |

Expected best **validation** AUROC: XGBoost 0.841 (N=1) to 0.849 (N=64); cnn_conv 0.820 to 0.876; cnn_attn 0.803 to 0.859 (N=32). The gap changes sign: at N = 1 a random CNN configuration is worse than a random XGBoost configuration (13 of 64 cnn_conv trials and 6 of 36 cnn_attn trials had validation AUROC below 0.8, XGBoost none), at N = 2 they are level, and from N = 4 the CNNs lead. So the conclusion "CNN beats XGBoost" depends on the CNN having been searched; with one or two random configurations the opposite would have been reported. XGBoost is nearly insensitive to the search (validation range 0.836-0.847 at N=1, p10-p90) and flattens after about 8 trials. The CNN curves are still rising at N = 64 (cnn_conv) and N = 32 (cnn_attn), so the true tuned CNN level is not located and the gap is probably a lower bound at this protocol. The 10-90% spread columns in `budget_curves.csv` are over search orders drawn from a finite pool without replacement and shrink to zero at N = pool by construction; do not read them as uncertainty at large N.

## Compute is not equal at equal N
Seconds in the observed order: 64 XGBoost trials 2,852 s; 64 cnn_conv trials 6,642 s; 32 cnn_attn trials 4,349 s (median per trial 43 s, 73 s and 109 s). The CNN curve at N = 16 (cnn_conv, 2,018 s) already exceeds the XGBoost curve at N = 64 (2,852 s) on test and validation, so the conclusion does not rest on trial count alone. Not measured: the same wall-clock budget on different hardware (XGBoost ran on the same GPU).

## What this shows
- Under a properly specified architecture search (which addresses, for single-seed models on this one biosample, the "no architecture search" limitation of notebooks 07-15, without removing it for the other biosamples or for ensembles), the GM12878 CNN advantage over a tuned 6-mer XGBoost does not shrink with budget; the best validation-selected CNN is +0.051 (conv) or +0.025 (attention) AUROC above the best validation-selected XGBoost on the GC+CpG-matched test set, with intervals from test-window resampling only.
- Selected conv configuration (depth 3, 128 filters, kernel 15, dilation 4, pool 4, batchnorm, dropout 0.28, lr 0.004, weight decay 0.08) was not in the notebook-07 family (which has no depth-3 stack, dilation or batchnorm), so the earlier CNNs may have been under-specified; this is a hypothesis, since the selected configuration was not ablated and the cause of the gain was not tested (see below).

## What this does not show
- **One biosample (GM12878).** Nothing here for T cell or K562.
- **Single models, one seed per trial.** The notebook-13 edge (+0.012 ShallowCNN, +0.020 AttnCNN) is for 3-5 seed ensembles against a seed ensemble of XGBoost; sizes are not comparable. Training-seed noise is inside the search-order spread, not separated.
- **Winner's curse on validation.** The selected trial's validation AUROC (0.876) is the maximum of 64; test AUROC full (0.867) is lower, as expected, and the reported test gaps use test data not used for selection.
- **The XGBoost side is also not saturated or maximal.** Its best validation AUROC here (0.8493) is below the notebook-11 selected model (0.8524, cap 8,000 trees, 3 + 8 configurations); the trial cap of 1,500 trees was reached by several low-learning-rate trials (best trial 1,489 iterations). Its matched test AUROC (0.7558) is close to notebook 11 (0.7575, seed 0), so the deficit is small relative to the +0.025 to +0.051 gaps, but a higher cap or different features (notebook 15: k8 and spaced k-mers were worse than 6-mers) could shift it a little.
- **Why the CNN wins is untested.** The gain could be local sequence context, composition features that 6-mer frequencies do not capture, or both; notebook 14 localised the earlier edge to local context but this experiment did not repeat that analysis for the new architectures.
- cnn_attn stopped at 36 trials by the time guard; its budget curve ends at N = 32 and compares with XGBoost at the same N.
- Seconds were measured on a shared Kaggle GPU; they are indicative.

## Files
`budget_curves.csv`, `gap_curves.csv`, `final_gap.csv`, `trials.csv` (per-trial validation and test AUROC, epochs, seconds, configuration) and `protocol.json` in `experiments/runs/20261203_irg-23-tuning-budget/results/`. Per-family best models (validation-selected over the whole pool) were pushed from the Kaggle kernel output by kernel `irg-23b-push-tuning-budget-to-hf`, run by the user on 2026-12-03; the kernel completed on Kaggle and the files landed and were listed on the private HF repo `PxALabs/irg-tuning-budget`.

GPU hours: about 4.2 is wall-clock accounting by the builder (14,720 s + 473 s plus session start-up), not the Kaggle quota page figure.
