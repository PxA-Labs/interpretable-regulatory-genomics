# Adversarial negative mining (experiment 53)

Status: **complete.** Precommitted design and rules: `docs/research/exp49_53_plans.md` #53.
Jobs: stage-1 x9 + stage-2 x9 (two-stage; stage-2 auto-launched as each stage-1 landed).
Numbers from `PxALabs/irg-cim-runs/exp53_*_stage{1,2}_seed{0,1,2}.json`.

## Result: **R1 = the "drop" branch - hard negatives HURT everywhere.** Training on the hardest
50% of GC+CpG-matched negatives (per-cell, by the 3-model stage-1 ensemble) drops matched AUROC
in every biosample, seed and model family:

| model | T cell | K562 | GM12878 |
|---|---|---|---|
| ShallowCNN | -0.059 [-0.067, -0.051] | -0.079 [-0.087, -0.072] | -0.057 [-0.064, -0.051] |
| tuned XGBoost | -0.054 [-0.060, -0.048] | -0.066 [-0.071, -0.061] | -0.063 [-0.069, -0.057] |
| CIM | **-0.087** [-0.095, -0.079] | **-0.123** [-0.130, -0.116] | **-0.117** [-0.125, -0.110] |

- By the precommitted reading, the "remaining margin is composition-anchored": removing the
  negatives the models find *easiest* removes training signal, and no real (harder) signal is
  learned - the harder negatives are not teaching motif content the models lack.
- CIM loses the most (2x the CNN/XGB loss), consistent with exp 49's dead pair head: it has the
  least representational room to absorb distribution shift.
- R2 (reported): the full-minus-matched gap does not shrink under mining (per-cell values in the
  JSONs).

Compute: 18 jobs, ~4.5 t4-hours. Write-up: this file; run record
`experiments/runs/20261224_irg-53-negmine/`.
