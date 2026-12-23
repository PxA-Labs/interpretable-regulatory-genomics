# Experiment 45: multi-seed hardening of the shuffle ladder — precommitted plan

Status: **research plan, nothing has been run.** Written 2026-12-23. The shuffle-ladder result
(the CNN edge is local arrangement at ~7-100 bp: 6-let shuffles cost CNNs 16-24% of above-chance
signal and XGBoost none) is single-seed and the manuscript leans on it for the CIM and
interpretability sections.

## Question

Does the 6-let and 100 bp block-shuffle profile of the saved CNN and XGBoost models hold across
seeds?

## Design

- Re-train the tuned ShallowCNN and tuned 6-mer XGBoost with seeds 1 and 2 for each of tcell,
  k562, gm12878 (seed 0 models exist from the benchmark), with the same configurations and
  selection rules as the published runs.
- Re-run the shuffle ladder on all seeds: 6-let shuffles and 100 bp block shuffles of the matched
  test windows, as in run 14 (`shuffle_ladder.md`), including the composition-model reference.
- Report per-biosample, per-seed: percent of above-chance matched signal lost to each shuffle,
  for both model families.

## Precommitted decision rules

- **R1: pass** if in every biosample, for every seed, the 6-let loss for CNNs exceeds the 6-let
  loss for XGBoost by at least 10 percentage points — the published qualitative claim
  ("arrangement, not composition") holds with seed uncertainty removed.
  **H0 otherwise**: the arrangement claim must be reported as seed-fragile.
- **R2 (reported, no rule):** seed standard deviations of all loss figures, and whether the
  100-bp block shuffle stays below 0.010 AUROC for every model and seed as published.

## Compute and artefacts

- 2 extra seeds x 2 models x 3 biosamples + scoring only: ~2-3 t4-hours, under $1.5.
- Outputs -> run record `experiments/runs/20261223_irg-45-shuffle-seeds/`, results to
  `PxALabs/irg-cim-runs`, models to `PxALabs/irg-cim-models`, write-up updating
  `docs/results/shuffle_ladder.md` context.

## What it cannot show

- Shuffled windows are off-distribution for CNNs (the original write-up's caveat stands);
  multi-seeding addresses variance, not that interpretation problem.
