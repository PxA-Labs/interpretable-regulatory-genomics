# Small-scale SSL test (experiment 60)

Status: **complete** (26/27 cells; one transient failure not rerun, noted below).
Precommitted design and rules: `docs/research/exp54_63_plans.md` #60. Jobs: exp60-full x26
(6-15m each), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/exp60_{bio}_{ssl,random,shuffled}_seed{seed}.json`.

## Result: **R1 = H0 in 3/3 — masked-LM pretraining at this scale does not help; it
slightly hurts.**

Seed-mean matched (GC+CpG 8x8) test AUROC:

| biosample | SSL trunk | random-init | shuffled-pretrain | SSL - random |
|---|---|---|---|---|
| T cell | 0.7443 ± 0.0050 | **0.7479 ± 0.0005** | 0.7441 ± 0.0037 | -0.0036 |
| K562 | 0.7662 ± 0.0021 | **0.7683 ± 0.0035** | 0.7661 ± 0.0022 | -0.0021 |
| GM12878 | 0.7554 ± 0.0020 | **0.7571 ± 0.0020** | 0.7575 (seeds 1/2) | -0.0017 |

The SSL-pretrained trunk is below random init in every biosample, at the seed-noise
scale. There is no gain for the R2 control to "recover": the shuffled-pretrain control
sits at the same level (-0.004 / -0.002 / +0.000 vs random), so the verdict is simply
*no pretraining effect at this scale* - not composition learning.

The pretraining diagnostics agree: heldout masked accuracy ~0.32 on the masked-LM task.
100k genome windows is far too small for a useful genomic language model, and whatever
it learns does not transfer to the composition-controlled cCRE task.

## Reading

This bounds the pretraining story from below, as exps 40/47 bound it from above:
AlphaGenome-scale pretraining passes the invariance bar (exp 40), Caduceus-scale
pretrained features help only frozen (run 37b, exp 47), and toy-scale SSL pretraining is
indistinguishable from random initialisation (this experiment). Pretraining benefits at
this benchmark appear only at large scale - there is no cheap small-scale version of the
effect.

Deviations (documented): one cell (gm12878, shuffled, seed 0) failed transiently and was
not rerun; the GM12878 shuffled mean uses seeds 1/2. Per-window predictions were not
persisted, so margins are assessed on seed means +/- SDs.

Compute: 26 t4-small jobs, ~4 t4-hours, ~$2. Write-up: this file; run record
`experiments/runs/20261224_irg-60-ssl/`.
