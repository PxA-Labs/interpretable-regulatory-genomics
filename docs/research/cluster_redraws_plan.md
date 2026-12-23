# Experiment 44: hardening the cluster-split residual (stratified-control redraws) — precommitted plan

Status: **research plan, nothing has been run.** Written 2026-12-23. Addresses the README known
limit: the label-stratified cluster control (`cluster_control_w33.md`) used **one** stratified
assignment and **one** clustering rule; its residual (+0.016 to +0.028) supports a central claim
of the manuscript (the cluster-split drop is not just size and positive-rate).

## Question

Is the chromosome-minus-cluster residual stable under repeated random stratified assignments
and under a second clustering threshold?

## Design

- Same clusters as run 26 (8-mer Jaccard, tau = 0.20), same models (tuned 6-mer XGBoost,
  ShallowCNN, seeds 0/1/2), same three biosamples.
- 5 independent stratified re-assignments (different random draws matching each split's size and
  positive count exactly, positive rate 0.500) instead of one; plus the original tau = 0.20
  clustering re-run at tau = 0.15 and tau = 0.25 for the stratified control only.
- Report the distribution of the chromosome-minus-cluster gap across draws and thresholds,
  with chromosome-cluster bootstrap intervals per draw.

## Precommitted decision rules

- **R1: pass** if the residual gap is above 0 (interval excluding 0) in **all** draws for at
  least 2 of 3 biosamples for both models — the claim stands and is now stable.
  **H0/fail** if the sign flips across draws in any biosample: the residual is an assignment
  artefact and the manuscript claim must be weakened to "under the original assignment".
- **R2 (reported, no rule):** the spread of the residual across the 5 draws and 3 thresholds,
  per biosample — the uncertainty the single-draw estimate was missing.

## Compute and artefacts

- Re-assignment is cheap (no retraining: models are re-scored on re-partitioned windows; if saved
  model predictions per window are unavailable for run 26 models, re-train the 2 models x 3
  biosamples x 3 seeds once and score all assignments from them): ~2-4 t4-hours, under $2.
- Outputs -> run record `experiments/runs/20261223_irg-44-cluster-redraws/`, results to
  `PxALabs/irg-cim-runs`, write-up updating `docs/results/cluster_control_w33.md` context.

## What it cannot show

- Still one clustering algorithm (8-mer Jaccard), one reference genome, cCRE labels; the
  residual's *cause* remains unidentified — this run only tests its *stability*.
