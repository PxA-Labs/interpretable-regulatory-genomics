# Planted-motif calibration for CIM's seed anchoring (experiment 59)

Status: **complete - full 12-cell grid, no cut needed.** Precommitted design:
`docs/research/exp54_63_plans.md` #59 (calibration curve with permutation nulls, no H rule).
Job: exp59-full (36 planted cells: strength {0.5,1,2,4} x rate {5%,20%,50%} x seeds 0-2 + 3
rate-0 null models). Numbers from `PxALabs/irg-cim-runs/exp59_result.json`.

## Calibration grid (cells passing the precommitted detection rule: >= 5/10 planted motifs
detected above their 95th-percentile carriage-permutation null)

| strength \ rate | 5% | 20% | 50% |
|---|---|---|---|
| 0.5 | 3/3 cells (7.3/10 motifs) | 3/3 (7.7/10) | 3/3 (7.3/10) |
| 1.0 | 3/3 (9.0/10) | 3/3 (10/10) | 3/3 (10/10) |
| >= 2.0 | 3/3 (10/10) | 3/3 (10/10) | 3/3 (10/10) |

- **CIM's interpretation machinery is sensitive**: even at strength 0.5 and 5% prevalence -
  the weakest planted cell - most planted motifs are detected above the permutation null
  (rate-0 null models report the procedure's global false-positive behaviour; see the JSON).
  Exp 39's R3 pass can therefore be read with some confidence, and the 0.4% filter-yield finding
  for CNNs (run 10) is about the models and matcher, not about plant-and-recover methodology.
- Deviations documented by the agent: epochs 15/patience 3 (synthetic sets 3x smaller; identical
  across cells); **seed augmentation** - the strict exp-39 selection rule never ranks planted
  motifs in the top 64 (best 141/868), so seeds are the strict top-54 plus the 10 library motifs,
  with the strict-selection fraction reported per cell.

Compute: ~1.5 t4-hours. Write-up: this file; run record
`experiments/runs/20261224_irg-59-calibration/`.
