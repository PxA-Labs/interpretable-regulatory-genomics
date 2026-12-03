# Notebook 27: training-time debiasing against GC / CpG (W4.2)

Run `20261203_irg-27-debiasing` (Kaggle v2, GPU T4, 4,414 s). Hypotheses and the decision rule are in the notebook header and were committed before any run. All numbers below are read from `experiments/runs/20261203_irg-27-debiasing/results/`. Intervals are 95% window bootstraps on the 3-seed ensemble (500 replicates); they do not include training-seed variance.

> Amendment 2026-12-03 (post-audit, the committed notebook header and precommitted rule are unchanged): the notebook header states that matched-set AUROC is "0.09-0.17 lower than on the full test set", attributed to notebooks 05, 08 and 13. That range is not traced to a committed output in this PR. The baselines in this run give full minus matched AUROC of 0.103 (K562 CNN), 0.098 (K562 XGB), 0.084 (GM12878 CNN) and 0.090 (GM12878 XGB) (`auroc_ensemble.csv`). Use these values. The matched set is also a sub-population that drops easy extreme-composition windows, so the gap is not purely the shortcut (`docs/results/cpg_ablation.md`).

## Question

Notebooks 05, 08 and 13 show that GC and CpG o/e carry much of the signal. If the composition shortcut is removed at training time, does AUROC on the GC+CpG-matched test set improve, and what does it cost on the full set and per element class? Biosamples: K562 and GM12878 (T-cell not run, to keep the supplement small).

## Design (short)

- Arms for the ShallowCNN (nb07 architecture, lr 1e-3, 30 epochs max, patience 5): baseline; **grl** (adversary on the pooled conv features predicting 8 GC bins and 8 CpG o/e bins behind a gradient-reversal layer, lambda ramped 0 to 1 over 3 epochs); **reweight** (weight P(y)/P(y|GC x CpG cell), 8x8 quantile cells, clip 20); **matched** (training set subsampled to equal positives and negatives in each cell; 45,992 of 81,079 training windows in K562, 61,622 of 91,717 in GM12878).
- XGBoost control (6-mer frequencies, notebook-11 selected configuration): baseline, reweight (sample weights), matched. No gradient-reversal analogue exists, so the control covers two of three arms.
- Checkpoint and early-stopping selection for every arm and both families used the matched validation subset, not the plain validation set. Test chromosomes were not used for selection. Consequence: the matched-set metric is also the selection metric, so a matched-set gain is partly what the protocol optimises; the independent check is the probe and the per-class results below.

## Precommitted verdict

- **H1 is met for the CNN, by the reweight and matched arms.** Matched-test ensemble AUROC gain over the CNN baseline (95% CI): reweight +0.054 [0.047, 0.060] in K562 and +0.034 [0.028, 0.040] in GM12878; matched +0.054 [0.048, 0.061] and +0.031 [0.026, 0.037]. Lower bounds exceed 0 in both biosamples.
- **The grl arm fails and does the opposite**: matched-set gain -0.130 [-0.140, -0.119] (K562) and -0.133 [-0.141, -0.125] (GM12878).
- Not CNN-specific: the same-arm XGBoost gains are also positive with intervals excluding 0 (reweight +0.032 K562, +0.020 GM12878; matched +0.034, +0.029), though smaller than the CNN gains. The reading "debiasing helps because of the training distribution, for both model families" is supported; "CNNs benefit more from debiasing" is a descriptive observation only (no test was precommitted).

## Ensemble AUROC (seed-averaged)

| Biosample | Family | Arm | Full test | GC+CpG matched |
|---|---|---|---|---|
| K562 | CNN | baseline | 0.868 | 0.765 |
| K562 | CNN | grl | 0.696 | 0.635 |
| K562 | CNN | reweight | 0.838 | 0.819 |
| K562 | CNN | matched | 0.831 | 0.820 |
| K562 | XGB | baseline | 0.873 | 0.775 |
| K562 | XGB | reweight | 0.859 | 0.807 |
| K562 | XGB | matched | 0.834 | 0.808 |
| GM12878 | CNN | baseline | 0.850 | 0.766 |
| GM12878 | CNN | grl | 0.750 | 0.633 |
| GM12878 | CNN | reweight | 0.818 | 0.800 |
| GM12878 | CNN | matched | 0.809 | 0.797 |
| GM12878 | XGB | baseline | 0.846 | 0.756 |
| GM12878 | XGB | reweight | 0.839 | 0.776 |
| GM12878 | XGB | matched | 0.814 | 0.785 |

Composition-only reference (logistic regression on [GC, CpG o/e]): full test 0.746 (K562), 0.714 (GM12878); matched test 0.515 and 0.513. So the matched set does remove the composition shortcut for this reference model.

## Cost on the full test set

Full-set drops (arm minus baseline, CNN): reweight -0.031 (K562), -0.033 (GM12878); matched -0.037, -0.042; all intervals exclude 0. XGBoost drops are smaller for reweight (-0.014, -0.007) and similar for matched (-0.039, -0.032). Part of the full-set drop is expected, because the full set rewards composition. It does not by itself show a shortcut was removed.

## Per class (class vs background; CNN gain over baseline, full / matched)

| Biosample | Class | reweight full | reweight matched | matched-arm full | matched-arm matched |
|---|---|---|---|---|---|
| K562 | PLS | -0.054 | +0.058 | -0.072 | +0.045 |
| K562 | pELS | -0.050 | +0.055 | -0.058 | +0.052 |
| K562 | dELS | +0.025 | +0.044 | +0.030 | +0.049 |
| GM12878 | PLS | -0.061 | +0.046 | -0.085 | +0.013 (CI -0.001, 0.027) |
| GM12878 | pELS | -0.048 | +0.038 | -0.062 | +0.025 |
| GM12878 | dELS | +0.007 | +0.014 | +0.015 | +0.023 |

PLS and pELS lose most on the full set (composition explains a large part of them: the composition-only reference reaches 0.88 / 0.87 for PLS vs background on the full set but about 0.53 / 0.55 when matched), while dELS does not lose and in fact gains in the full set. The PLS full-set drop is the one where removing real CpG signal is the plausible concern; the data here cannot separate "removed shortcut" from "removed real promoter signal" for PLS, since the labels themselves are annotations that probably depend on CpG-rich, H3K4me3-marked sites (background knowledge, not tested here). Intervals for all other cells are in `gains.csv`.

## Did the arms remove composition from the representation? (linear probe R2 on pooled features, fitted on validation, scored on test; mean of 3 seeds)

| Biosample | Arm | R2 GC | R2 CpG o/e |
|---|---|---|---|
| K562 | baseline | 0.884 | 0.837 |
| K562 | grl | 0.814 | 0.583 |
| K562 | reweight | 0.736 | 0.541 |
| K562 | matched | 0.734 | 0.517 |
| GM12878 | baseline | 0.853 | 0.817 |
| GM12878 | grl | 0.918 | 0.821 |
| GM12878 | reweight | 0.756 | 0.521 |
| GM12878 | matched | 0.748 | 0.456 |

Reweight and matched reduce linearly decodable CpG o/e substantially and GC modestly. GC is still decodable (R2 about 0.73-0.76), so these arms do not remove composition information from the features. Whether they reduce its use for the label is a hypothesis: no test of label reliance on composition was run (the per-class and matched-set results are consistent with it, not proof). The GRL adversary did not remove GC or CpG information in GM12878 (R2 not lower than baseline) and only partly in K562, while task performance collapsed.

## Why the GRL arm failed (what is and is not known)

GRL runs stopped early (6-22 epochs) with matched validation AUROC of 0.60-0.65, much lower than the other arms. The adversary saw all training windows, whose label is correlated with composition, so a strong reversal may push against the label signal itself (a hypothesis, not tested); the lambda of 1.0 was not swept. I did not run diagnostics on the adversary loss or lambda sensitivity, so whether a gentler or label-conditional adversary would work is untested. This arm should be read as "this plain GRL configuration failed", not "gradient reversal cannot work".

## Limitations and caveats

- One CNN architecture, fixed learning rate and no per-arm tuning; baseline, reweight and matched-arm CNNs reached the 30-epoch cap in nearly all runs (baseline 6 of 6, matched 6 of 6, reweight 5 of 6; one GM12878 reweight run stopped at 29; `train_log.csv`), so these arms, including the matched arm, may be under-trained. GRL runs stopped early (6-22 epochs).
- 3 seeds; bootstrap intervals are over test windows and exclude seed variance; per-seed values are in `train_log.csv`.
- The matched-set gain is partly what checkpoint selection and the matched-arm training optimise (same construct); the probe and per-class results are the checks that go beyond it.
- Matching uses 8x8 quantile cells; other binnings or additional covariates (repeat content, k-mer structure) were not examined. T-cell was not run.
- A better matched-set score does not show the remaining signal is regulatory; labels are cCRE annotations (docs/research/novelty_and_next_experiments.md section 5).
- Models: the push kernel `irg-27b-push-debiased-to-hf` (CPU) was run by the user on 2026-12-03 and completed on Kaggle; the files landed on Hugging Face and were listed there (`PxALabs/irg-debiased`, private). Earlier agent attempts to run it failed on the missing HF_TOKEN secret and uploaded nothing. The HF contents were not re-verified file by file in this PR.
