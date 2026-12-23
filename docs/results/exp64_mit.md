# MIT-style mechanistic invariance tests (experiment 64)

Status: **complete.** Precommitted design and rules: `docs/research/exp64_67_plans.md` #64.
Jobs: exp64-full x3 (tcell 15m, k562 20m, gm12878 31m). Numbers from
`PxALabs/irg-cim-runs/mit64_*.json`.

## Result: **R1 FAIL for every model in every biosample** - none of the benchmark's models pass a
mechanistic invariance test; composition moves them far more than positional logic does.

Probe/AT-titration sensitivity ratios (rule bar: > 3x; observed 0.10-0.43 everywhere):

| model | positional ablation | spacing | strand orientation | AT-titration sensitivity |
|---|---|---|---|---|
| CIM | 0.10-0.20 | 0.14-0.19 | 0.10-0.17 | 0.15-0.17 |
| ShallowCNN | 0.23-0.36 | 0.23-0.36 | 0.14-0.23 | 0.05-0.08 |
| XGB 6-mer | 0.14-0.19 | 0.10-0.14 | 0.17-0.19 | 0.10-0.13 |

- Inserting pure AT/GC compensation tracts moves every model's score (0.05-0.17) far more than
  masking the motif-bearing decile, moving the strongest CIM motif sites, or reverse-complementing
  the motif instance (0.01-0.03 each). The motif-decile ablation contrast is flat.
- This extends the MIT paper's genomic-language-model failure (arXiv 2604.06549, read at abstract
  level; full text still to verify before manuscript citation) to **small trained-from-scratch
  models**: the failure mode is not a scale artefact.
- Composition decodability of the scores: 0.76-0.79. Sanity: CIM matched AUC reproduces exp 39
  exactly (0.6977/0.7018/0.7119); the in-job XGB 32-trial search reproduces 0.7407 on T cell.

## Caveats

- R1's "the probes move the score by more than 3x AT sensitivity" is strict; both ALL and ANY
  readings are recorded in the JSONs - every reading fails.
- tcell/k562 CNNs loaded from the Hub (grid42 f128 seed 0); gm12878 retrained in-job (recorded).

Compute: ~$0.5. Write-up: this file; run record `experiments/runs/20261224_irg-64-mit/`.
