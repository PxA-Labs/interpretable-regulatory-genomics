# Experiment 68: seed ensembles under the matched protocol — precommitted plan

Status: **research plan; smoke may precede this PR, full runs launch only after merge.** Written
2026-12-24. Exp 52 found the single-seed CNN-vs-XGBoost matched gaps are within seed noise
(>= 9/10 sign stability fails everywhere) yet the 10-seed ensembles recovered a small real edge
(ensemble-mean CNN minus ensemble-mean XGB: tcell +0.0044, k562 +0.0074, gm12878 +0.0157, the
last two bootstrap-positive). But exp 52 never evaluated the *ensemble as a configuration*: no
ensemble-vs-best-single-seed comparison, and its ensemble-vs-ensemble interval used the
10-subsample-mean XGB rather than the tuned XGBoost configuration the benchmark actually reports.

## Question

Does a 10-seed ShallowCNN ensemble (arithmetic mean of the seeds' per-window test probabilities)
beat (a) the best single seed and (b) the tuned 6-mer XGBoost at matched composition, and what is
the ensemble's invariance gap (full minus matched AUROC)?

## Design

- Per biosample (tcell, k562, gm12878), on the benchmark's GC-matched tables
  (`{bio}_gc_matched.parquet`):
- **ShallowCNN**: the notebook-07 protocol exactly as exp 52 ran it — nf 128, k 15, batch 256,
  RC-flip augmentation, strand-averaged prediction, AdamW wd 0.01, ReduceLROnPlateau (factor
  0.1, patience 3), <= 60 epochs, early stopping patience 8 on validation AUROC; learning rate
  **fixed at 0.003**, the validation-selected rate of exp 52 for all three biosamples (no sweep,
  which also saves ~25% of exp 52's CNN compute); seeds 0..9.
- **Ensemble**: arithmetic mean of the 10 seeds' per-window test probabilities (a single score
  vector per window; no retraining).
- **Tuned 6-mer XGBoost**: exp 52/63's grid-42 protocol — a **32-trial** validation search on the
  FULL training set (rng 2301, identical draw distributions), best trial selected on validation
  AUROC; that trial's model (early-stopped on validation) *is* the tuned XGBoost, evaluated on
  the same test windows. No subsample-seed refits (exp 52's data-resampling arm is not needed
  here).
- **Per-window probabilities (new vs exp 52, which saved aggregates only)**: every CNN seed's
  full-test probability vector and the XGB's are saved in the output JSON (rounded to 6 dp) with
  window ids (chrom, start), labels and the matched flag, so the ensemble, both bootstraps and
  any re-pairing/re-ensembling can be recomputed offline.
- Metrics everywhere: matched AUROC on the GC x CpG 8x8 matched subset of the test split
  (mseed 0), full AUROC on the whole test split, gap = full − matched.
- **Paired window bootstrap** (B=2000, rng 0, resampling matched-test windows, AUROC difference
  on each resample): (i) ensemble minus best single seed, (ii) ensemble minus tuned XGBoost,
  (iii) secondary: ensemble minus validation-best seed.
- **Best single seed** = argmax matched test AUROC over the 10 seeds — the strongest single-seed
  competitor. This is oracle selection on the evaluation set, which biases *against* the
  ensemble and makes R1 conservative. The validation-best seed (the honest deployable choice) is
  reported alongside with its own bootstrap.

## Precommitted decision rules

- **R1: the ensemble beats the best single seed** if the paired window bootstrap lower bound
  (2.5th percentile) of AUROC(ensemble) − AUROC(best single seed) is > 0 in >= 2 of 3
  biosamples. **H0 otherwise**: ensembling must be reported as not beating seed selection.
- **R2: the ensemble beats tuned XGBoost** at the same bar (lower bound of
  AUROC(ensemble) − AUROC(tuned XGB) > 0 in >= 2 of 3 biosamples). **H0 otherwise.**
- **R3 (reported, no rule)**: the ensemble's full-minus-matched invariance gap vs the 10 single
  seeds' gaps (does ensembling shrink, enlarge or leave the invariance gap unchanged?), plus
  per-seed matched/full AUROCs and the secondary ensemble-vs-val-best-seed bootstrap.

## Compute and artefacts

- Script `hf_jobs/68-ensembles/train.py` (adapted from `hf_jobs/52-variance/run.py`), one job per
  biosample, smoke first (LIMIT 512: 3 seeds, 3 epochs, 2 XGB trials — every code path kept).
- 10 CNN trainings + 32-trial XGB search per biosample ≈ 1.2–1.6 t4-hours each; 1 smoke + 3 fulls
  ≈ **~5 t4-hours, cap $3**.
- Outputs: `exp68_{bio}.json` (per-seed matched/full, ensemble matched/full/gap, both bootstraps,
  xgb matched, per-window probabilities) → `PxALabs/irg-cim-runs`. No model upload (the
  per-window probabilities make the ensemble recomputable; single-seed CNN weights were already
  archived by exp 52).

## What it cannot show

- The ensemble is evaluated as a fixed 10-seed configuration; whether the edge grows with more
  seeds (learning-curve of ensemble size) is out of scope. Seed-level uncertainty of the
  ensemble itself (which seeds landed in the mean) is only partly covered — the window
  bootstrap covers test sampling, not seed-draw uncertainty; the saved per-window probabilities
  allow an offline seed-jackknife if needed later.
