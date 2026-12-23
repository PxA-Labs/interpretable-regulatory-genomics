# Attribution stability across seeds (experiment 57)

Status: **complete.** Precommitted design and rules: `docs/research/exp54_63_plans.md` #57.
Jobs: exp57-full x3 (tcell/k562/gm12878; the tcell job was relaunched once after a transient
registry-pull failure). Numbers from `PxALabs/irg-cim-runs/exp57_*.json`.

## Result: **R1 = PASS, decisively.** Interpretation-by-construction is far more stable across
seeds than post-hoc attribution - in every biosample, with intervals excluding zero.

| biosample | CIM top-10 motif overlap (seeds) | CNN attribution cross-seed Spearman | difference [95% CI] |
|---|---|---|---|
| T cell | **1.00** | 0.377 | +0.623 [+0.622, +0.625] |
| K562 | **1.00** | 0.364 | +0.636 [+0.634, +0.637] |
| GM12878 | **0.90** | 0.365 | +0.535 [+0.534, +0.536] |

- The CNN's gradient x input attribution vectors agree across seeds at a median Spearman of
  only **~0.36-0.38** in every biosample: a different seed gives a materially different
  explanation of the same windows. This is the repo's first quantified instance of the
  "accuracy without consistent attributions" warning its novelty scan cited (Majdandzic et al.).
- CIM's exact per-motif contribution vectors produce **identical top-10 motif lists across
  seeds** in T cell and K562 (overlap 1.0) and 0.9 in GM12878; every top-10 entry is a named,
  JASPAR-seeded motif (share 1.0).
- The stability gap (+0.53 to +0.64) is bootstrap-positive in all three biosamples, exceeding
  the rule's 2-of-3 requirement.

## Interpretation and caveats

- CIM's stability is partly by construction (seeded, anchored filters); the honest claim is
  *by-construction interpretation is reproducible by arithmetic*, not that CIM's explanations
  are more *correct* - exp 39's R1 shows its accuracy is lower.
- CNN attribution: strand-averaged prediction, gradient x input on the matched test windows;
  CIM target: top-10 by |contribution| per window (both choices precommitted in the script).
- The comparison uses the notebook-07 ShallowCNN fleet (seeds 0-2) already published in
  `irg-cnn-baselines`.

Compute: ~0.25 t4-hours. Write-up: this file; run record
`experiments/runs/20261224_irg-57-attribstability/`.
