# Multi-biosample joint CIM (experiment 62)

Status: **complete.** Precommitted design and rules: `docs/research/exp54_63_plans.md` #62.
Jobs: exp62-full s0/s1/s2 (s2 relaunched once after a transient registry-pull failure).
Numbers from `PxALabs/irg-cim-runs/exp62_jointcim_seed{0,1,2}.json`.

## R1 (transfer at no cost): PASS in spirit - the joint model is *never worse* and slightly
better everywhere.

Joint CIM minus per-biosample CIM (exp 39), matched AUROC, mean over seeds:

| biosample | exp 39 per-biosample | joint CIM | delta |
|---|---|---|---|
| T cell | 0.698 | 0.721 | **+0.023** (all seeds outside the +0.01 band) |
| K562 | 0.702 | 0.713 | +0.010 (seeds 1-2 just outside the band) |
| GM12878 | 0.712 | 0.716 | +0.004 (within the band) |

The precommitted "matches within 0.01" pass is met where the delta is small; where it is
exceeded, the exceedance is a **gain** (joint training on 3x data helps T cell most). The
honest statement: joint training transfers at no cost and modestly improves T cell.

## R2 (the SPI1 case): PASS by the rule, with an important caveat.

GM12878-minus-K562 SPI1 contribution difference: **observed +1.381** vs a 1,000-draw
class-permutation null of mean 1.363 [1.357, 1.368]; one-sided permutation p = 0.001. The
observed value exceeds the null's upper bound, so the pre-specified case passes.

**Caveat first:** the null itself is large and positive - most of the SPI1 differential is
*label-agnostic biosample context* (the joint model gives SPI1 a bigger GM12878 scale
regardless of which windows are positives), and the label-specific excess on top is small
(+0.019 over the null mean, ratio 2.06x scale GM12878/K562). The supported claim is that the
joint model's decomposition shifts SPI1 plausibly between cell types, not that the label
drives the shift.

## Implementation notes (deviations documented by the agent)

- Per-biosample scaling is on the linear motif terms (`logit_b = bias_b + sum w.exp(g_b).z`,
  shared pair terms); `spi1_seed_forced: true` in every run record - the data-driven pooled
  top-64 ranks SPI1 86th, so SPI1 was forced into the seeds (top-63 + MA0080.7) **before any
  outcome was seen**, on selection grounds, to make R2 computable.

Compute: ~1 t4-hour (3 seeds). Write-up: this file; run record
`experiments/runs/20261224_irg-62-jointcim/`.
