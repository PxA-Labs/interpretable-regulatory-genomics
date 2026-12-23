# Experiment 43: is the Caduceus gain the same signal as the CNN edge? — precommitted plan

Status: **research plan, nothing has been run.** Written 2026-12-23. Follow-up flagged after the
last session: Caduceus frozen embeddings are the only language model with a robust gain
(+0.019 to +0.028, `docs/results/` stage 1b and 37c), and the CNNs hold the only architecture
edge (GM12878, local arrangement at 7-100 bp, `shuffle_ladder.md`). Whether these are two
signals or one has not been tested.

## Questions

1. Does a stack of the tuned CNN and a Caduceus-embedding expert beat both single experts at
   matched composition?
2. Does a CNN trained on the Caduceus expert's residuals learn anything (i.e. is there signal
   left that the embedding does not carry)?

## Design

- Experts (all as in runs 33/37/38, selected on validation only): E1 tuned 6-mer XGBoost;
  E2 tuned conv CNN; E3 XGBoost on Caduceus embeddings (32-trial search as in stage 1b).
- Q1: logistic stack on out-of-fold expert probabilities (as run 38, C1/C2 style), 3 biosamples,
  seeds 0/1/2, matched-set AUROC with chromosome-cluster bootstrap.
- Q2: take the Caduceus expert's test residuals (label minus calibrated probability), train the
  tuned CNN configuration to predict them on train/val (residual targets from out-of-fold expert
  predictions), and report whether the residual CNN improves the stacked model (C2 + residual CNN).
- Embeddings: the published `PxALabs/irg-lm-embeddings` caduceus_ph pretrained and random variants
  (no new GPU inference needed).

## Precommitted decision rules

- **R1 (Q1): H1** if the stack {E1, E2, E3} beats the best single expert on matched AUROC with a
  bootstrap lower bound above 0 in at least 2 of 3 biosamples. H0: the signals are redundant.
- **R2 (Q2): pass** if C2 + residual CNN beats C2 by a lower-bound-positive margin in at least
  2 of 3 biosamples — i.e. the CNN adds signal the embedding lacks. Fail = the CNN edge is
  largely contained in the Caduceus embedding's signal.
- **R3 (control):** the same stack with the *random* Caduceus embedding in place of the pretrained
  one must not meet R1 (if it does, R1 is a capacity artefact, and the verdict is withdrawn).

## Compute and artefacts

- Mostly XGBoost/logistic on cached embeddings + ~12 CNN trainings: ~4-6 t4-hours, under $3.
- Outputs -> run record `experiments/runs/20261223_irg-43-caduceus-cnn/`, results to
  `PxALabs/irg-cim-runs`, write-up `docs/results/caduceus_cnn_stack.md`.

## What it cannot show

- Stack weights describe the fitted ensemble, not biology; residual training is a heuristic
  probe, not an information-theoretic decomposition.
- Caduceus pretraining saw hg38 (test chromosomes included) — inherited caveat from run 37.
