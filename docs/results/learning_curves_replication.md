# Does the GM12878 learning-curve pattern replicate on K562 and T cell? (notebook 32, experiment W4.4 replication)

Run `20261205_irg-32-learning-curves-replication` (Kaggle v2, GPU, 5,728 s of script wall-clock; v1 was the smoke timing run and is not a result). Question: notebook 29 found on GM12878 that ShallowCNN-256 overtakes 6-mer XGBoost from 10% of the training windows and ShallowCNN-128 only at 100% (with a tie at 30%). Does the same pattern appear on K562 and T cell when the same grid and the same precommitted rule are applied? Same data, split (train chr1-14,X,Y / val chr15-18 / test chr19-22) and test sets as notebooks 07-15. Hypotheses, rule and the "holds / fails / different" reading were fixed in the notebook header before the first run. Source files: `experiments/runs/20261205_irg-32-learning-curves-replication/results/{k562,tcell}/` (`learning_curves_summary.csv`, `learning_curves_raw.csv`, `protocol.json` for the rule outcomes and seed intervals, `xgb_search.csv`) and the run log.

## Design and deviations from notebook 29

| dimension | run here | notebook 29 (GM12878) |
|:--|:--|:--|
| biosample | K562 (81,079 train windows), T cell (59,568) | GM12878 |
| training size | 1%, 3%, 10%, 30%, 100% (K562 810 / 2,432 / 8,108 / 24,324 / 81,079; T cell 596 / 1,787 / 5,957 / 17,870 / 59,568), class-stratified, nested per seed | same fractions |
| CNN arms | ShallowCNN 128 and 256 filters | 8, 32, 128, 256 filters and AttnCNN-128 |
| k-mer arm | XGBoost on 6-mer frequencies, C0 (notebook-11 selected configuration of the biosample) vs Csmall per size on validation AUROC (seed 0); C0 won at every size in both biosamples | same procedure with the GM12878 configuration |
| seeds | 3 (0-2), paired by seed | 3 |
| CNN learning rate | 0.003 fixed, not retuned for K562 or T cell | 0.003 |

Precommitted deviations (stated in the notebook header, forced by the 2.4 GPU-hour ceiling of this track): AttnCNN-128 and the 8- and 32-filter CNNs were dropped, so the AttnCNN row and the narrow-CNN rows of notebook 29 are not replicated here. Cost of the full run: K562 3,340 s, T cell 2,388 s (5,728 s, about 1.59 GPU-hours; the smoke run, whose runtime was not recorded, is extra).

Completeness check: both biosamples completed seeds 0, 1 and 2. The budget guard (a single `BUDGET_S` = 7,900 s for both biosamples, which could in principle have cut T cell seeds) did not trigger: no `BUDGET STOP` line in the log, `seeds_completed = [0, 1, 2]` and `budget_stop_after_seed = null` in both `protocol.json` files, and `n_seeds = 3` in every cell of both summary CSVs (90 model fits per the log: 2 biosamples x 3 seeds x 5 sizes x 3 models).

## Result: GC+CpG-matched test set (primary), AUROC, mean of 3 seeds (min-max over seeds)

K562 (matched test set 9,940 windows; full test set 15,863):

| model | 1% | 3% | 10% | 30% | 100% |
|:--|--:|--:|--:|--:|--:|
| XGBoost 6-mer | 0.644 (0.636-0.654) | 0.687 (0.677-0.692) | 0.726 (0.724-0.729) | 0.754 (0.752-0.755) | 0.773 (0.772-0.774) |
| ShallowCNN 128 | 0.635 (0.629-0.644) | 0.648 (0.628-0.660) | 0.693 (0.683-0.706) | 0.739 (0.728-0.746) | 0.770 (0.769-0.771) |
| ShallowCNN 256 | 0.646 (0.641-0.650) | 0.677 (0.671-0.682) | 0.719 (0.713-0.727) | 0.765 (0.763-0.766) | 0.787 (0.787-0.787) |

T cell (matched test set 6,514 windows; full test set 12,422):

| model | 1% | 3% | 10% | 30% | 100% |
|:--|--:|--:|--:|--:|--:|
| XGBoost 6-mer | 0.617 (0.616-0.618) | 0.657 (0.655-0.662) | 0.697 (0.692-0.701) | 0.723 (0.722-0.724) | 0.747 (0.743-0.751) |
| ShallowCNN 128 | 0.611 (0.610-0.613) | 0.628 (0.609-0.639) | 0.653 (0.616-0.679) | 0.715 (0.711-0.717) | 0.742 (0.739-0.748) |
| ShallowCNN 256 | 0.620 (0.615-0.628) | 0.648 (0.634-0.666) | 0.687 (0.673-0.702) | 0.737 (0.735-0.739) | 0.761 (0.758-0.766) |

Full-test-set AUROC and per-seed values are in the CSVs.

## Precommitted rule applied (CNN minus XGBoost, matched set, paired by seed)

"CNN ahead" needs the gap above 0 in every seed and a seed mean of at least +0.005; "k-mer ahead" is the mirror; otherwise "tie". Each cell: seed-mean gap, then the 95% t-interval over the 3 seeds in brackets (a rough interval, df = 2, t = 4.30) and the label. The ranges (min to max over seeds) are in `protocol.json`.

K562:

| CNN | 1% | 3% | 10% | 30% | 100% | rule outcome |
|:--|:--|:--|:--|:--|:--|:--|
| ShallowCNN 128 | -0.008 [-0.014, -0.003] k-mer | -0.038 [-0.062, -0.015] k-mer | -0.033 [-0.055, -0.011] k-mer | -0.015 [-0.041, +0.011] k-mer | -0.004 [-0.006, -0.002] tie | H0a (not CNN ahead at 100%) |
| ShallowCNN 256 | +0.002 [-0.016, +0.020] tie | -0.010 [-0.033, +0.013] tie | -0.007 [-0.018, +0.004] k-mer | +0.011 [+0.004, +0.018] CNN | +0.014 [+0.011, +0.017] CNN | H1 (crossover), CNN ahead from 30% |

T cell:

| CNN | 1% | 3% | 10% | 30% | 100% | rule outcome |
|:--|:--|:--|:--|:--|:--|:--|
| ShallowCNN 128 | -0.005 [-0.007, -0.003] k-mer | -0.029 [-0.068, +0.010] k-mer | -0.043 [-0.125, +0.038] k-mer | -0.008 [-0.016, -0.0001] k-mer | -0.005 [-0.021, +0.012] tie (seeds -0.012 to +0.001) | H0a (not CNN ahead at 100%) |
| ShallowCNN 256 | +0.004 [-0.010, +0.017] tie | -0.009 [-0.042, +0.023] tie | -0.010 [-0.041, +0.021] tie | +0.014 [+0.009, +0.019] CNN | +0.014 [0.000, +0.028] CNN | H1 (crossover), CNN ahead from 30% |

H0b (CNN ahead at every size) was not met by any model in either biosample. Crossover sizes are brackets between grid points: ShallowCNN-256 between 10% and 30% in both biosamples (K562 about 8,100 to 24,300 windows, T cell about 5,950 to 17,870).

## Replication verdict against GM12878 (reading precommitted in the notebook header)

| biosample | ShallowCNN-256 (GM12878: H1, CNN ahead from 10%) | ShallowCNN-128 (GM12878: H1, CNN ahead only at 100%, tie at 30%) |
|:--|:--|:--|
| K562 | different: H1, but the CNN is ahead only from 30% (at 10% it is k-mer ahead, -0.007) | fails: H0a; at 100% the gap is -0.004 (tie, all three seeds slightly negative) |
| T cell | different: H1, but the CNN is ahead only from 30% (at 10% a tie, -0.010 with a wide seed spread) | fails: H0a; at 100% the gap is -0.005 (tie, seeds -0.012 to +0.001) |

Neither biosample reproduces the GM12878 pattern as stated. What does carry over: the 256-filter CNN is ahead of 6-mer XGBoost at 100% and at 30% in both biosamples (+0.011 to +0.014 matched AUROC), and at 1% and 3% it is a tie, so "the CNN edge needs data" (H1) holds for the wide CNN everywhere it has been tested. What does not carry over: the edge at 10% (GM12878: +0.009 CNN ahead; here k-mer ahead or a tie) and any edge for the 128-filter CNN at 100% (GM12878: +0.009; here -0.004 and -0.005, both "tie").

## Saturation (descriptive): matched-AUROC gain from 30% to 100%

| biosample | XGBoost 6-mer | ShallowCNN 128 | ShallowCNN 256 |
|:--|--:|--:|--:|
| K562 | +0.019 | +0.030 | +0.022 |
| T cell | +0.024 | +0.028 | +0.024 |

All exceed the +0.005 "still rising" threshold: no curve has flattened (GM12878 values from notebook 29: +0.019 for XGBoost, +0.029 and +0.023 for ShallowCNN 128 and 256).

## What this shows

- On two further biosamples the answer to "when does a CNN beat 6-mer XGBoost" is again width-dependent and size-dependent, and the margin is small: at most +0.014 matched AUROC for the best CNN at 100%.
- The ShallowCNN-128 100% edge seen on GM12878 is not reproduced. It was +0.009 there, near the 0.005 threshold, so it was already fragile; here it is absent in both biosamples.
- The ShallowCNN-256 crossover is later here (30%) than on GM12878 (10%), but the grid is coarse: 10% is k-mer ahead in K562 and a tie in T cell, which is consistent with a crossover somewhere between 10% and 30% in these two biosamples and between 3% and 10% in GM12878.
- The T cell estimates are noisier than K562 (for example ShallowCNN-128 at 10% ranges 0.616 to 0.679 over seeds), which fits its smaller training set and smaller matched test set.
- A side observation, not part of the rule: on the full (unmatched) test set both CNNs are ahead of XGBoost at 1% in both biosamples (ShallowCNN-256 +0.013 K562, +0.020 T cell; ShallowCNN-128 +0.006 and +0.013) and not on the matched set. As in notebook 29, the size of an early CNN edge depends on which test set is used; the precommitted primary is the matched set.

## What this does not show

- Not a general answer: two biosamples, one test split (four chromosomes), 3 seeds. The seed intervals use df = 2 and are rough; several (for example every T cell interval for ShallowCNN-128 at 3% and 10%, and the ShallowCNN-256 100% interval in T cell, whose lower bound is 0.000) are wide enough that the labels at small sizes rest on the sign-and-threshold rule rather than on precise estimates.
- It does not show that CNNs cannot beat k-mers at small data, or that ShallowCNN-128 cannot beat XGBoost on K562 or T cell: the CNN learning rate was not retuned (see below).
- The AttnCNN row and the narrow CNNs (8, 32 filters) of notebook 29 were not run, so nothing is said about them on K562 or T cell.
- No claim about why wider CNNs do better, and no pooled claim across biosamples.

## Limitations

- 3 seeds only; min-max and df = 2 t-intervals are rough indications, not reliable confidence intervals.
- The CNN learning rate (0.003) was tuned only for GM12878 at 100% (notebook 07) and reused unchanged for K562 and T cell, at every size and width. A different rate could change the 128-filter result in particular; per-biosample retuning is the most important missing control.
- Reduced arms: AttnCNN-128 and 8/32-filter CNNs dropped (precommitted budget deviation).
- XGBoost was tuned only through a two-configuration search per size (the notebook-11 configuration of the biosample against one shallower alternative); C0 won every time, so there is no evidence the alternative was needed, but no wider per-size search was done.
- The full validation set is used for early stopping at every size, more than a 1% training set would normally come with; this applies to both families.
- One test split of four chromosomes; matched set rebuilt per biosample with the notebook-05/07 procedure. The 100% endpoints were not cross-checked here against the earlier K562 and T cell runs of notebooks 07 and 11.
- The single budget guard (7,900 s for both biosamples) was a design weakness that could have truncated T cell seeds; it did not (see the completeness check).

## Still needed

Per-biosample CNN learning-rate retuning; ShallowCNN-128/256 with more seeds; sizes between 10% and 30%; AttnCNN and narrow CNNs on K562 and T cell if those rows matter.
