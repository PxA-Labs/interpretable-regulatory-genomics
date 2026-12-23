# Experiments 49-53 (tiers 2-3): precommitted plans

Status: **research plans, nothing has been run.** Written 2026-12-23. Tracker:
`docs/research/experiment_programme_tracker.md`.

## 49. Planted-spacing grammar probe on CIM's pair head

**Question.** Exp 39's pairwise terms were neutral on real data. Can they *read spacing at all*?
**Design.** Insert JASPAR motif pairs (SPI1+IRF, GATA1+TAL1, AP-1 pairs) into GC-matched background
windows at controlled spacings {5,10,25,50,100,200} bp and both orientations; positives carry the
pair, negatives the same motifs apart (as in run 22's planted grammar); train CIM and ShallowCNN
and test whether the pair term's contribution varies with spacing. **Rule:** R1 pass if the
pair-term contribution differs across spacings with a bootstrap-positive slope (B=2000); H0 = the
pair head cannot represent spacing even when it is the only signal. **Compute:** ~2 t4-hours, < $1.5.

## 50. Adversarial composition challenge on CIM features

**Question.** How much GC can be recovered from CIM's standardised z-features by an adversary?
**Design.** Gradient-reversal head on CIM's 128 z-features trained to regress GC; report val/test
R^2 per biosample for CIM vs CIM-2 (exp 46) vs raw-max ablation (nostd). **Rule:** R1 pass if CIM-2's
adversarial R^2 is below CIM's by a bootstrap-positive margin in >= 2 of 3 biosamples = round-2
standardisation provably shrinks the composition channel. Fail = residual composition channel is
irreducible at the feature level. **Compute:** ~1 t4-hour, < $1.

## 51. Weak-label scaling test (genome-wide DNase peaks)

**Question.** Does 10x more, weaker-labeled data (ENCODE DNase peaks, whole genome) fix or amplify
composition reliance?
**Design.** Build a larger training set: positives = the biosample's DNase peak regions (ENCODE
narrowPeak, released, GRCh38; select from the exp 41-pinned DNase experiments), negatives =
GC-matched windows as in the benchmark; train ShallowCNN and XGBoost at 1x (cCRE benchmark), 3x,
10x data volume; evaluate on the SAME cCRE matched test sets. **Rules:** R1: matched AUROC rises
with volume (positive slope, bootstrap interval excluding 0) = scale helps; H0 = scale does not
transfer to the composition-controlled task. R2 (reported): the full-minus-matched gap trajectory.
**Compute:** data build ~1h + trainings ~4-5 t4-hours, < $3.

## 52. Variance decomposition of the headline gaps (10-seed ensembles)

**Question.** How much of each headline CNN-vs-XGBoost gap is init/seed noise?
**Design.** 10-seed ShallowCNN and 10-subsample-seed XGBoost per biosample on the matched sets;
decompose gap variance into init vs data-resampling components (Bouthillier-style); report
interval-corrected gap for each biosample. **Rule:** R1: any biosample whose previously reported
gap sign is reproduced in >= 9 of 10 seed pairs = "stable"; sign flips = the gap is within seed
noise and must be reported as such in the manuscript. **Compute:** ~30 trainings, ~4 t4-hours, < $2.

## 53. Adversarial negative mining

**Question.** Do models trained on the *hardest* GC-matched negatives (those scoring highest under
the current models / flagged by clustering) become more or less composition-reliant?
**Design.** Two-stage: stage 1 trains the standard models; stage 2 retrains with negatives
re-sampled to be the top-scoring 50% under stage-1 models (same GC matching), 3 biosamples,
CNN+XGB+CIM, seeds 0/1/2. **Rules:** R1: matched AUROC rises vs stage 1 (bootstrap-positive,
>= 2 of 3) = hard negatives teach real signal; H0 or a *drop* = the remaining margin is
composition-anchored. R2 (reported): full-minus-matched gap change. **Compute:** ~5 t4-hours, < $3.
