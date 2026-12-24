# Fine-tuned vs frozen Caduceus (experiment 47)

Status: **complete.** Precommitted design and rules: `docs/research/exp46_48_plans.md` #47.
Jobs: wave-1 x3 (`6b2c3430b`/`6b2c3432b`/`6b2c3434b`, 12 runs) + wave-2 x3
(`6b2c45231`/`6b2c4525b`/`6b2c45281`), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/{bio}_ft_*.json`.

**Caveat first:** Caduceus was pretrained on hg38 including our test chromosomes
(chr19-22); as in run 37, any absolute performance is an upper bound. The per-window
pretraining-overlap map is not published and not derivable, so the precommitted
non-overlap test (R3) cannot be run - recorded as a standing caveat rather than a
measured control.

## Result: **R1 = H0 in 3/3 — fine-tuning does not beat the frozen model; it actively
hurts in two of three biosamples.**

Validation-selected arm per biosample, matched (GC+CpG 8x8) test AUROC, seeds 0/1/2:

| biosample | arm | fine-tuned | frozen-emb XGB | ft - frozen (seed 0, B=2000) |
|---|---|---|---|---|
| T cell | adapter 1e-4 | 0.6646 ± 0.0009 | 0.7054 | **-0.0403** [-0.0466, -0.0334] |
| K562 | full 1e-4 | 0.7222 ± 0.013 | 0.7343 | -0.0004 [-0.0066, +0.0056] |
| GM12878 | full 1e-4 | 0.6998 ± 0.0068 | 0.7196 | **-0.0275** [-0.0332, -0.0215] |

The fine-tuned model also loses to tuned 6-mer XGBoost in every biosample (e.g. T cell
-0.076 [-0.085, -0.066]; K562 -0.036; GM12878 -0.063). Full-test AUROC stays high
(~0.86), so the damage is specific to matched composition.

**R2 = FAIL 3/3.** Full-minus-matched gaps: 0.193 / 0.115 / 0.113 against the 0.03 bar.
Fine-tuning moves the model *toward* composition reliance, not away from it: the frozen
trunk's embeddings keep more composition-independent signal than the same trunk after
task fine-tuning.

## Reading

This closes the Caduceus arc that runs 37b/38 opened: frozen Caduceus embeddings add a
small matched-composition gain over 6-mers (+0.019-0.028, run 37b), stacking them with
other experts does not add more (run 38, H0), and now fine-tuning destroys the gain
entirely. Under a composition-controlled benchmark, the pretrained trunk is most useful
*frozen* - as a fixed feature extractor - and every attempt to adapt it to the task
pushes it back onto the composition shortcut the benchmark removes. Combined with
experiment 41 (multi-track heads do not help) and experiment 39 (architectural
invariance does not help), the programme now has three independent demonstrations that
at this scale, task adaptation increases composition reliance.

Deviations (documented): wave-2 JSONs carry aggregates only, so the paired window
bootstrap exists on seed 0; seeds 1/2 give the seed spread. Validation selection used a
2,048-window val subsample (rng 12345). Adapter arm = head + last layer unfrozen
(482,817 of 7.73M parameters).

Compute: ~18 short fine-tunes + in-job baselines, ~2.2 t4-hours (~$2.2). Write-up: this
file; run record `experiments/runs/20261224_irg-47-caduceus-ft/`.
