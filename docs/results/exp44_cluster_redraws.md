# Cluster-control redraws (experiment 44)

Status: **complete.** Precommitted design and rules: `docs/research/cluster_redraws_plan.md`.
Jobs: exp44-v2 x3 (tcell 3h3m, k562 4h1m, gm12878 4h45m), all COMPLETED (the first
16-22m fleet used the train-once shortcut and is superseded - see Deviations). Numbers
from `PxALabs/irg-cim-runs/exp44_{bio}_clusterredraws.json` (15 draws per biosample:
5 randomised assignments x taus {0.15, 0.2, 0.3}; XGB and ShallowCNN retrained per draw).

## Result: **R1 = FAIL - run 31's cluster residual is an assignment artefact.**

The W3.3 claim (run 31): with chromosome-matched size and positive rate, 36-54% of the
chromosome-minus-cluster AUROC gap survives a cluster resplit (+0.016 to +0.028, all
intervals above zero) - "the gap is not just cluster membership". Experiment 44 redraws
the assignment five times and retrains both models per draw:

| residual gap (chromosome - cluster), 15 draws | mean ± sd | positive draws | CI excludes 0 |
|---|---|---|---|
| XGB, T cell | -0.0114 ± 0.0116 | 4/15 | **0/15** |
| XGB, K562 | -0.0054 ± 0.0063 | 3/15 | **0/15** |
| XGB, GM12878 | -0.0170 ± 0.0232 | 5/15 | **0/15** |
| CNN, T cell | -0.0145 ± 0.0199 | 5/15 | **0/15** |
| CNN, K562 | -0.0106 ± 0.0125 | 5/15 | **0/15** |
| CNN, GM12878 | -0.0225 ± 0.0236 | 5/15 | **0/15** |

The sign flips across draws in every (biosample, model) cell; no draw anywhere has a CI
excluding 0. By the precommitted rule, the manuscript claim must be weakened to
**"under the original assignment"** - and R2 quantifies what the single-draw estimate was
missing: draw-to-draw uncertainty of roughly ±0.01-0.02 AUROC, larger than the claimed
residual itself.

## Reading

This is the programme's second assignment-artefact finding (after exp 65's contamination
routes) and it matters for the same reason: the benchmark's structural controls (cluster
splits, chromosome splits) are themselves noisy instruments at this dataset size. The
honest statement is now: the chromosome-minus-cluster gap is *consistent with zero*
under re-assignment; whatever drove run 31's +0.02 was the particular greedy solution,
not a stable residual. Run 31's write-up (`docs/results/cluster_control_w33.md`) should
be read with this correction.

Deviations (recorded in the JSON protocol block): tau 0.30 instead of the planned 0.25
(available taus: 0.1/0.15/0.2/0.3/0.5); the primary gap retrains per draw (original W3.3
protocol) - the plan's train-once re-scoring shortcut is reported as the secondary
"rescored" gap (its test set is ~70% chromosome-train windows, dominated by train-set
membership); greedy tie-breaks randomised per draw seed, since a deterministic greedy
degenerates (J=0 before the local search, giving five identical draws).

Compute: v2 fleet ~11.8 t4-h (~$4.7) + superseded first fleet ~1 t4-h; ~$5.1. Write-up:
this file; run record `experiments/runs/20261224_irg-44-cluster-redraws/`.
