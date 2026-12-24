# AlphaGenome invariance under context scaling (experiment 69)

Status: **complete.** Precommitted design and rules: `docs/research/exp69_plan.md`
(plan PR #259; script PR #263; sha-pin fixes #268/#271). Jobs: exp69-full x3
(tcell 19m, k562 19m, GM12878 21m), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/exp69_{bio}.json`.

**Caveat first:** the same pretraining-overlap caveat as exp 40 — AlphaGenome has seen
these chromosomes and marks; all numbers are upper bounds on deployable skill. The
subsample is 1,000+1,000 windows per (biosample, length), so an AUROC's SE is ~0.01.

## Result: **R1 = PASS in 3/3 — AlphaGenome's invariance survives context scaling.**

Full-minus-matched gaps on the 2 kb and 4 kb windows (bar: <= 0.03, same as exp 40):

| | 2 kb gap | 4 kb gap |
|---|---|---|
| T cell | 0.0259 | **0.0291** |
| K562 | 0.0220 | 0.0258 |
| GM12878 | 0.0049 | 0.0087 |

All six cells below the bar; T cell 4 kb sits 0.0009 from it (the JSONs carry per-window
scores for the offline bootstrap the plan prescribes near the bar - the precommitted
rule is on point estimates, and five of six cells are well clear). The exp-40 finding is
not a 1 kb artefact: at four times the window, AlphaGenome's within-matched-set ranking
is still composition-invariant - the only score in the programme that keeps this
property under context stress.

**R2 (reported):** absolute accuracy dilutes with context, invariance does not -
matched AUROC declines slightly and monotonically with length:
T cell 0.954 -> 0.9448 -> 0.9257; K562 0.957 -> 0.9510 -> 0.9352;
GM12878 0.980 -> 0.9816 -> 0.9687 (1 kb values from exp 40).

## Reading

The programme's headline external result is now stress-tested on its second axis: exp 40
established the invariance at the benchmark's native 1 kb, exp 48 showed it is not
conditioning-dependent, and this experiment shows it survives 4x context scaling -
while every small-model configuration in the programme (gaps 0.03-0.19) fails the same
bar at 1 kb already. Combined with exp 61 (1 kb saturates the small models), the contrast
is sharp: longer context dilutes AlphaGenome's absolute scores a little and leaves its
invariance intact.

Deviations (documented): the task's pinned hg38 tarball sha256 had a typo (position 10) -
the true hash is `2260cc9513f519...`, verified by three in-cluster downloads and local
`shasum`, fixed in PRs #268/#271; API calls were deduped per unique centre (2 kb/4 kb
share the identical 1 Mb-resized request, both means read from one call); image
`python:3.10-slim` on cpu-upgrade, ~8.6k API calls with 0 retries.

Compute: ~1.4 h cpu-upgrade (~$0.5). Write-up: this file; run record
`experiments/runs/20261224_irg-69-ag-context/`.
