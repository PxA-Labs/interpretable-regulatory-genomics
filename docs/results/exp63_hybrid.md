# Hybrid CIM -> XGBoost (experiment 63)

Status: **complete.** Precommitted design and rules: `docs/research/exp54_63_plans.md` #63.
Jobs: exp63-full x9 (3 biosamples x 3 seeds, 20-35m each; two transient-failure reruns
`6b2c535e1`/`6b2c535fb` landed), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/exp63_{bio}_seed{seed}.json`.

## Result: **R1 = H1 in 3/3 — CIM's motif features add signal that 6-mers do not subsume.**

XGBoost on [6-mer features | CIM z-features (128)] minus XGBoost on 6-mers alone,
matched test AUROC, paired window bootstrap B=2000 (every cell CI-positive):

| biosample | seed 0 | seed 1 | seed 2 | seed mean |
|---|---|---|---|---|
| T cell | +0.0156 [+0.0094, +0.0214] | +0.0180 [+0.0118, +0.0237] | +0.0201 [+0.0141, +0.0260] | **+0.0179** |
| K562 | +0.0073 [+0.0032, +0.0117] | +0.0068 [+0.0026, +0.0114] | +0.0056 [+0.0016, +0.0101] | **+0.0066** |
| GM12878 | +0.0143 [+0.0096, +0.0188] | +0.0162 [+0.0116, +0.0207] | +0.0169 [+0.0122, +0.0216] | **+0.0158** |

## Reading

This is the programme's first unambiguously positive result for the interpretable model.
Experiment 39 asked "does CIM beat tuned XGBoost?" and the answer was a clean no
(-0.04 to -0.07). Experiment 63 asks the right question for an interpretable model:
*do its features carry information the strong baseline lacks?* The answer is yes, in
all nine cells, by +0.006 to +0.020 matched AUROC - and per exp 52's noise floor
(single-seed gaps under ~0.01 under-resolve), the T cell and GM12878 margins
(+0.016-0.018) are comfortably above seed noise, while K562's (+0.007) is marginal.

The paired reading of 39 and 63 is the honest summary: CIM is not a better *classifier*
than tuned k-mers at matched composition, but its 128 named-motif z-features are a
better *representation* than k-mers alone - they measure something (motif presence,
standardised against composition) that 6-mer counts do not, and a boosted model will
happily use it. For the manuscript this reframes the interpretable model from
"competitive baseline" to "complementary feature set", with the hybrid as the
best small-model configuration the programme has produced.

Compute: 9 t4-small jobs, ~4 t4-hours, ~$2. Write-up: this file; run record
`experiments/runs/20261224_irg-63-hybrid/`.
