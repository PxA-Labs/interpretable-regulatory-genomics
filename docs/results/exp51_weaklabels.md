# Weak-label (DNase-peak) scaling test (experiment 51)

Status: **complete (within achieved volumes).** Precommitted design and rules:
`docs/research/exp49_53_plans.md` #51. Jobs: exp51-full x9 (tcell/k562/gm12878 x 1x/3x/10x).
All numbers from `PxALabs/irg-cim-runs/exp51_*.json`.

## Result: **R1 = H0.** Adding weak DNase-peak labels does not raise matched AUROC - and the
planned volumes could not be reached.

**Volume shortfall (documented by the jobs themselves):** the pinned DNase experiments hold far
fewer summits than the plan's 3x/10x targets. Achieved volumes: **T cell 2.75x, GM12878 1.45x,
K562 1.12x**; all three 10x cells were recorded as identity-skips (identical to 3x, not
retrained). The H0 therefore holds *within the achieved range*, which is far below the plan's
10x endpoint - a genuine but bounded negative.

| biosample | volume | CNN matched AUROC | XGB matched AUROC |
|---|---|---|---|
| T cell | 1x -> 2.75x | 0.7483 -> 0.7493 (+0.001) | 0.7413 -> 0.7532 (**+0.012**) |
| K562 | 1x -> 1.12x | 0.7694 -> 0.7634 (-0.006) | 0.7698 -> 0.7673 (-0.003) |
| GM12878 | 1x -> 1.45x | 0.7529 -> 0.7478 (-0.005) | 0.7550 -> 0.7524 (-0.003) |

- Only one cell moves positively beyond noise (T cell XGB, +0.012, within its bootstrap band
  overlapping the 1x band's upper half); every other cell is flat or slightly down, and the
  positive cell does not meet the precommitted "positive slope, interval excluding 0" bar.
- R2 (reported): the full-minus-matched gap does not shrink with volume either (T cell CNN
  0.138 -> ~0.14; XGB 0.147 -> ~0.15 at 2.75x) - weak labels do not reduce composition reliance.

## Interpretation and caveats

- Weak DNase peaks are noisier than cCRE labels; diluting a clean benchmark with 1.5-2.75x weak
  data leaves matched performance unchanged. The "scale fixes composition reliance" claim gets
  no support at these volumes.
- The additive design (benchmark + disjoint weak extras, train chromosomes only) is leak-free
  and the evaluation stays on the original cCRE matched test sets, so the comparison is clean.
- The 10x endpoint of the plan was **not tested** - the K562 weak pool (4,968 windows) is the
  binding constraint. Any future claim about larger volumes needs a larger peak set or genome-wide
  sampling.

Compute: 9 jobs, ~2.6 t4-hours. Write-up: this file; run record
`experiments/runs/20261224_irg-51-weaklabels/`.
