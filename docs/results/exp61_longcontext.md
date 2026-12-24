# Long-context (2/4 kb) test (experiment 61)

Status: **complete.** Precommitted design and rules: `docs/research/exp54_63_plans.md` #61.
Jobs: exp61-full x3 (tcell 52m, k562 1h10m, gm12878 1h16m), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/exp61_{bio}.json` (common matched subset across lengths; paired
bootstrap B=2000 seed 0).

## Result: **R1 = H0 for the CNN (0/3), context helps only the k-mer baseline (XGB 2/3).**

2 kb minus 1 kb matched AUROC on the common matched subset:

| model | T cell | K562 | GM12878 | CI-positive |
|---|---|---|---|---|
| ShallowCNN | -0.0087 [-0.0206, +0.0038] | +0.0031 [-0.0066, +0.0131] | +0.0004 [-0.0087, +0.0095] | 0/3 |
| XGBoost 6-mer | -0.0182 [-0.0296, -0.0067] | **+0.0131 [+0.0043, +0.0216]** | **+0.0121 [+0.0036, +0.0203]** | 2/3 |
| CIM | -0.0235 [-0.0370, -0.0104] | **+0.0149 [+0.0043, +0.0253]** | +0.0038 [-0.0064, +0.0139] | 1/3 |

1 kb already saturates the task for the neural model: doubling the window adds nothing
for the CNN anywhere (and hurts in T cell). The only family that benefits is the k-mer
baseline - and only in K562/GM12878, by ~+0.013, consistent with more context simply
meaning more k-mer volume. Notably the benchmark's central design choice - 1 kb windows
- is not what limits the models we can train.

**R2 (reported): more context does not close the composition gap.** Full-minus-matched
gaps stay large at both lengths (T cell CNN 0.137 -> 0.141; XGB 2 kb gaps 0.125-0.141),
and the 4 km stress evaluation of the 2 kb-trained models degrades every family
(e.g. T cell XGB matched 0.733 -> 0.685) - a length-shift sanity check, not a result.

Compute: 3 t4-small jobs, ~2.6 t4-hours, ~$1.5. Write-up: this file; run record
`experiments/runs/20261224_irg-61-longcontext/`.
