# Conservation-conditional evaluation (experiment 54)

Status: **complete.** Precommitted design and rules: `docs/research/exp54_63_plans.md` #54.
Jobs: exp54-full x3. Numbers from `PxALabs/irg-cim-runs/exp54_*.json` (+ conservation-attach
parquets).

## Result: **R1 = models DO use conserved signal.** Masking each window's 100 highest-phyloP
bases (composition-preserving permutation within those positions) drops matched AUROC in every
biosample and model, with bootstrap CIs excluding zero:

| model | T cell | K562 | GM12878 |
|---|---|---|---|
| ShallowCNN | **-0.087** [-0.078, -0.095] | -0.066 [-0.060, -0.072] | **-0.094** [-0.087, -0.101] |
| CIM | -0.073 [-0.064, -0.082] | -0.043 [-0.036, -0.050] | -0.082 [-0.075, -0.090] |

- For the first time in this benchmark, a matched-set signal component is *attributable* to
  something specific: conserved bases carry signal that both families read (and lose when
  masked). This partially rehabilitates the "grammar beyond composition" story: exp 39-51's H0s
  were not because the models read composition alone, but because tuned XGBoost exploits
  composition more cheaply than grammar.
- **R2 (reported, no monotone trend):** matched AUROC by conservation tercile is non-monotone
  (middle tercile highest for the CNN arm in all three biosamples) - conservation is not a simple
  difficulty axis.
- Deviations documented by the agent: train/val per-base phyloP fetched fresh from the pinned
  UCSC bigWig (cache covers test windows only); reduced epoch budgets applied *identically to
  both arms* (internally valid A-vs-B); the 206 all-NaN unmappable cache windows are never masked.

Compute: ~2.7 t4-hours. Write-up: this file; run record
`experiments/runs/20261224_irg-54-conservation/`.
