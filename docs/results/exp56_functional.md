# Functional validation overlay: STARR-seq and CRISPRi (experiment 56)

Status: **complete.** Precommitted design: `docs/research/exp54_63_plans.md` #56 (reported with
bootstrap orderings, no H rule). Job: exp56-full `6b2c3bb9b` (10,243 STARR windows chr19-22,
487 CRISPRi elements / 1,292 pairs - run-24 lists reproduced exactly, sanity Spearman 0.915 vs
log2(out/in)). Numbers from `PxALabs/irg-cim-runs/exp56_result.json`.

## Orderings (bootstrap B=2000)

**STARR activity** (K562; conditional on run 24's caveat that the first column is an activity
measure): AUROC - tuned XGB **0.662** [0.644, 0.680] > ShallowCNN 0.649 [0.629, 0.668] >
AlphaGenome DNase 0.630 [0.605, 0.655] ~ CIM 0.626 [0.607, 0.646]. Spearman - **AlphaGenome
0.279** > tuned XGB 0.268 > CNN 0.249 > CIM 0.204. No family separates cleanly; the intervals
overlap pairwise except XGB-vs-CIM on AUROC.

**CRISPRi hits** (AUPRC vs prevalence 0.040): AlphaGenome 0.052, XGB 0.040, CIM 0.038, CNN 0.036
- **no model beats its prevalence baseline materially**, reproducing run 24's H0 with two more
families and a pretrained predictor added.

- Reading: consortium-label champions do not transfer to measured activity; the modest ordering
  (XGB on AUROC, AlphaGenome on Spearman) is within overlapping uncertainty - the manuscript
  should report the ordering WITH the intervals, not the point ranking alone.
- AlphaGenome was scored fresh (~10.5k API calls, ~9.1k/h) because exp 40's saved scores cover
  benchmark windows only.

Compute: ~0.7 t4-hours. Write-up: this file; run record
`experiments/runs/20261224_irg-56-functional/`.
