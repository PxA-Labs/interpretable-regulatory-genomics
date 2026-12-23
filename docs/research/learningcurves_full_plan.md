# Experiment 42: the full learning-curve grid (completing W4.4) — precommitted plan

Status: **research plan, nothing has been run.** Written 2026-12-23. Completes the W4.4 gap
named in the README's known limits: runs 29/32 covered only 128/256-filter CNNs and a few
fractions; the GM12878 crossover did not replicate in T cell and K562.

## Question

Does a wide CNN overtake tuned 6-mer XGBoost with data size in a way that generalises across
biosamples and filter counts, or was the partial grid's pattern a GM12878 artefact?

## Design

- Grid: ShallowCNN with n_filters in {32, 64, 128, 256} at training fractions {1, 3, 10, 30, 100}%
  of the GC-matched training set, for each of tcell, k562, gm12878, seeds 0/1/2 at every cell
  (the partial grid used single seeds; that is its documented weakness). 4x5x3x3 = 180 trainings,
  at most 60 epochs, early stopping patience 8 as in the benchmark. Filter count is the only
  architectural change (width 15 as published).
- Baseline: the tuned 6-mer XGBoost of each biosample at 100% data (already published; re-derived
  identically in-job for the curves' endpoints) plus XGBoost at each fraction for the crossover
  question (data-fraction XGBoost was not run before either).
- Metric: full and GC+CpG matched test AUROC per cell; curves of AUROC vs training fraction per
  filter count, per biosample.

## Precommitted decision rules

- **R1 (crossover): H1** if, in at least 2 of 3 biosamples, the 256-filter CNN beats fraction-matched
  XGBoost at 100% data with a paired window-bootstrap lower bound above 0 (B=2000, seed 0). H0
  otherwise: the partial grid's crossover does not generalise.
- **R2 (small-data regime, reported, no rule):** the best CNN minus XGBoost gap at 1-3% data,
  per biosample — expected negative per the partial grid; reported to bound the "pretrained models
  help at low data" claim.
- **R3 (scaling slope): pass** if AUROC of the 256-filter model rises monotonically (within one
  seed standard deviation) with fraction in all biosamples. Fail = the curves are not learning
  curves in the usual sense at this scale.

## Compute and artefacts

- ~180 trainings x ~2-6 min (fractions below 100% are cheaper) on t4-small: ~12-15 GPU-hours,
  under $6. Inputs: `PxALabs/irg-lm-windows`. Outputs: per-cell JSONs and the grid as CSV ->
  `PxALabs/irg-cim-runs` (or a sibling `irg-learningcurves-runs` dataset, maintainer's choice);
  models only for the 100% cells -> `PxALabs/irg-cim-models`.
- Run record: `experiments/runs/20261223_irg-42-learningcurves/`; write-up `docs/results/`.

## What it cannot show

- One architecture family (ShallowCNN) only; AttnCNN excluded by budget.
- cCRE-label circularity inherited; fixed chromosome split.
