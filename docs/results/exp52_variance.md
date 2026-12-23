# Variance decomposition of the headline gaps (experiment 52)

Status: **complete.** Precommitted design and rules: `docs/research/exp49_53_plans.md` #52.
Jobs: exp52-full x3 (tcell `6b2c3648b24e6835cb6238a2`, k562 `6b2c364a1ba84414f28d0cee`,
gm12878 `6b2c364d1ba84414f28d0cf3`), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/exp52_{bio}.json` (10-seed ShallowCNN, 10-subsample tuned XGBoost
per biosample, matched sets).

## Result: **R1 = no headline CNN-vs-XGBoost gap is "stable" — all are seed-noise-scale.**

By the precommitted rule (prior gap sign reproduced in >= 9 of 10 seed pairs):

| biosample | prior headline gap (CNN - XGB) | sign reproduced | stable? |
|---|---|---|---|
| T cell | -0.006 (negative) | **7/10** | no |
| K562 | -0.004 (negative) | **7/10** | no |
| GM12878 | +0.007 to +0.012 (positive) | **8/10** | no |

The single-seed CNN-vs-XGBoost differences reported in earlier runs (23/33 and the
headline tables) are within seed noise and must be reported as such in the manuscript.

**But seed-averaging recovers a small real advantage.** The 10-seed CNN ensemble vs the
10-subsample XGB mean:

| biosample | ensemble gap | 95% window-bootstrap CI |
|---|---|---|
| T cell | +0.0044 | [-0.0026, +0.0112] |
| K562 | **+0.0074** | [+0.0022, +0.0125] |
| GM12878 | **+0.0157** | [+0.0102, +0.0209] |

CI-positive in K562 and GM12878. Note the tension in K562: the *mean per-seed* gap stays
slightly negative while the *ensemble* gap is positive — the CNN's advantage lives in
seed-averaging (variance reduction), not in the average single run.

## What drives the noise

Bouthillier-style decomposition of the matched-gap variance:

| | var(CNN init) | var(XGB data draw) | ratio |
|---|---|---|---|
| T cell | 1.53e-5 | 0.50e-5 | ~3.1x |
| K562 | 0.97e-5 | 0.44e-5 | ~2.2x |
| GM12878 | 0.72e-5 | 0.49e-5 | ~1.5x |

CNN init noise dominates the gap variance (1.5-3x the XGB resampling noise); the
predicted combined sd (0.0035-0.0045) matches the observed gap sd (0.0038-0.0057), so the
decomposition accounts for essentially all of it.

Implication for the programme: comparisons of single-seed neural runs against tuned
classical baselines (the form of most earlier H0/H1 verdicts here) under-resolve differences
below ~0.01 AUROC. Verdicts in this range should either use ensembles or be reported with
seed intervals — a methodological caveat the manuscript needs.

Compute: 3 t4-small jobs, ~5.2 t4-hours, ~$2 credits. Write-up: this file; run record
`experiments/runs/20261224_irg-52-variance/`.
