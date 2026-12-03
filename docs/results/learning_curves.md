# When does a CNN beat 6-mer XGBoost? Learning curves on GM12878 (notebook 29, experiment W4.4)

Run `20261203_irg-29-learning-curves` (Kaggle v2, GPU, 7,255 s; v1 was an 817 s timing run and is not a result). Question: with 1% to 100% of the GM12878 training windows, at what training-set size, and at what CNN width, does a CNN overtake XGBoost on 6-mer frequencies? Same data, split (train chr1-14,X,Y / val chr15-18 / test chr19-22) and test sets as notebooks 07-15. Hypotheses and the decision rule were fixed in the notebook header before the first run.

## What was run (reduced grid) and what was not

The plan's full W4.4 grid (3 biosamples, 7 sizes, 6 filter counts, both CNNs, 5 seeds) was estimated at about 20 GPU-hours, above this track's 4 GPU-hour ceiling. This run covers:

| dimension | run here | not run |
|:--|:--|:--|
| biosample | GM12878 | T cell, K562 |
| training size | 1%, 3%, 10%, 30%, 100% (918 / 2,752 / 9,172 / 27,515 / 91,717 windows; class-stratified, nested per seed) | other sizes |
| ShallowCNN filters | 8, 32, 128, 256 | 16, 64 |
| AttnCNN filters | 128 | all other widths |
| XGBoost | 6-mer frequencies, 2 configurations per size, chosen on validation AUROC (seed 0) | full per-size tuning |
| seeds | 3 (0-2); the subset drawn for a seed is shared by all models | 5 seeds |
| CNN learning rate | 0.003 fixed (notebook-07 choice for GM12878) | per-size or per-width retuning |

GPU cost: 7,255 s (v2) plus 817 s (v1) of script wall-clock, about 2.24 GPU-hours (Kaggle start-up and notebook conversion add a few minutes not counted). Per seed, the measured cost (summed over the 5 sizes) was about 60 s (8 filters), 100 s (32), 390 s (128), 665 s (256), 795 s (AttnCNN-128), 395 s (XGBoost). Extrapolating these to the plan's grid gives roughly 20-30 GPU-hours; the AttnCNN cost at other widths was not measured, so the upper end is uncertain.

## Result: GC+CpG-matched test set (primary), AUROC, mean of 3 seeds (min-max over seeds)

| model | 1% | 3% | 10% | 30% | 100% |
|:--|--:|--:|--:|--:|--:|
| XGBoost 6-mer | 0.627 (0.622-0.630) | 0.682 (0.677-0.690) | 0.713 (0.711-0.714) | 0.738 (0.735-0.740) | 0.758 (0.757-0.758) |
| ShallowCNN 8 | 0.561 | 0.572 | 0.588 | 0.619 | 0.630 |
| ShallowCNN 32 | 0.596 | 0.615 | 0.650 | 0.684 | 0.700 |
| ShallowCNN 128 | 0.621 (0.614-0.628) | 0.654 (0.648-0.661) | 0.704 (0.695-0.709) | 0.738 (0.733-0.741) | 0.766 (0.763-0.769) |
| ShallowCNN 256 | 0.636 (0.628-0.641) | 0.678 (0.675-0.683) | 0.722 (0.720-0.723) | 0.755 (0.755-0.756) | 0.779 (0.778-0.779) |
| AttnCNN 128 | 0.514 | 0.572 | 0.609 | 0.701 | 0.764 (0.756-0.772) |

At 100% the XGBoost value (0.7575) and the ShallowCNN-128 value (0.7661) agree with the earlier runs (notebook 11: 0.7575; notebook 07: 0.7643 +/- 0.0023), so the pipeline reproduces the known endpoints. Full-test-set AUROC and per-seed numbers are in `results/learning_curves_summary.csv` and `learning_curves_raw.csv`.

## Precommitted rule applied (CNN minus XGBoost, matched set, paired by seed)

"CNN ahead" needs the gap above 0 in every seed and a seed mean of at least +0.005; "k-mer ahead" is the mirror; otherwise "tie".

| CNN | 1% | 3% | 10% | 30% | 100% | rule outcome |
|:--|:--|:--|:--|:--|:--|:--|
| ShallowCNN 128 | -0.006 k-mer | -0.029 k-mer | -0.009 k-mer | -0.001 tie | +0.009 CNN (seeds +0.006 to +0.012) | H1 (crossover), but only at the last grid point |
| ShallowCNN 256 | +0.009 tie | -0.004 tie | +0.009 CNN | +0.017 CNN | +0.021 CNN | H1 (crossover); the CNN is ahead from 10% on |
| AttnCNN 128 | -0.113 k-mer | -0.110 k-mer | -0.104 k-mer | -0.037 k-mer | +0.007 tie (seeds -0.001 to +0.015) | H0a (not ahead at 100%) |
| ShallowCNN 8 | -0.066 k-mer | -0.110 k-mer | -0.125 k-mer | -0.119 k-mer | -0.128 k-mer | H0a |
| ShallowCNN 32 | -0.031 k-mer | -0.067 k-mer | -0.063 k-mer | -0.054 k-mer | -0.058 k-mer | H0a |

H0b (CNN ahead at every size) was not met by any model. The crossover sizes are brackets between grid points: ShallowCNN-256 between 3% and 10% (about 2,750 to 9,200 windows), ShallowCNN-128 between 30% and 100%.

## What this shows

- There is no single crossover. Whether a CNN beats 6-mer XGBoost depends mainly on width: with 8 or 32 filters it loses at every size (by 0.03 to 0.13 AUROC), with 128 it overtakes only at the full training set by a small margin, with 256 it is ahead from 10%.
- At 1% and 3% of the data the best CNN is at most level with XGBoost, not clearly ahead (ShallowCNN-256 is "tie" on the matched set). So in this grid the CNN edge needs data; it is not an advantage that exists at tiny training sizes on the matched set.
- No curve has flattened. The matched-AUROC gain from 30% to 100% is +0.019 for XGBoost, +0.011 / +0.016 / +0.029 / +0.023 for ShallowCNN 8 / 32 / 128 / 256 and +0.063 for AttnCNN-128; all exceed the +0.005 "still rising" threshold. The AttnCNN is the steepest: it would plausibly keep gaining with more data, but that is an extrapolation, not a result here.
- The 100% edge is consistent with notebooks 13-15 for GM12878 (a few thousandths to about two hundredths over 6-mer XGBoost, depending on model width).

## What this does not show

- Not a general answer: one biosample, one test split (four chromosomes), 3 seeds. The seed ranges above are min-max over three runs, not confidence intervals, and the ShallowCNN-128 100% result (+0.009) is close to the 0.005 threshold.
- The result for ShallowCNN-128 is classified H1 by the written rule, but its "crossover" rests on one grid point; reading it as a crossover is weaker than for ShallowCNN-256.
- The full-test-set comparison is not identical to the matched one: ShallowCNN-256 is "CNN ahead" at all five sizes on the full set (gap +0.005 to +0.021) but "tie" at 1% and 3% on the matched set, and ShallowCNN-128 is only a "tie" at 100% on the full set (+0.002). The size of the edge depends on which test set is used; the precommitted primary was the matched set.
- Tuning is unequal in a size-dependent way. XGBoost's configuration was tuned at 100% in notebooks 09 and 11; the alternative shallower configuration lost on validation at every size (so no evidence it was needed, but only one alternative was tried). The CNN learning rate (0.003) was tuned only at 100% for 128 filters and reused for other widths and sizes; the 8- and 32-filter CNNs and small-size CNNs may be under-tuned, and the AttnCNN at small sizes may suffer from this (it is near chance at 1%). The poor results for narrow CNNs are therefore partly a tuning question, not only a capacity one.
- The full validation set (about 20,500 windows) is used for early stopping at every size, which is more validation data than a 1% training set would normally come with; this applies to both families but may favour whichever model is more sensitive to early stopping.
- No claim about why wider CNNs win (more motif-like detectors, more local context, easier optimisation are all untested), and nothing here concerns T cell or K562.

## Still needed for the full W4.4 grid (not done)

T cell and K562 (shallow 128/256 and XGBoost, 3 seeds, about 1.2 GPU-hours each by this run's timings); filters 16 and 64; AttnCNN at other widths; per-width CNN learning-rate re-tuning (the most important missing control); extra sizes between those run; 5 seeds. See the run record for the accounting.
