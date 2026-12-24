# Seed ensembles under the matched protocol (experiment 68)

Status: **complete.** Precommitted design and rules: `docs/research/exp68_plan.md`
(plan + script PR #260, merged before any full run). Jobs: exp68-full x3 (tcell 1.06h,
k562 1.24h, GM12878 1.27h), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/exp68_{bio}.json` (per-window probabilities per seed saved - the
aggregates-only gap that made exp 52's bootstraps impossible is closed for this run).

## Result: **R2 = PASS 3/3 - the ensemble is the first CNN configuration with CI-positive
wins over tuned XGBoost everywhere. R1 = PASS 2/3 (oracle definition; deployable
comparison 3/3).**

| | T cell | K562 | GM12878 |
|---|---|---|---|
| ensemble matched AUROC | 0.7501 | 0.7794 | 0.7743 |
| best single seed (oracle) | 0.7467 | 0.7698 | 0.7623 |
| tuned XGBoost | 0.7407 | 0.7694 | 0.7550 |
| R1: ens - best seed (lo) | -0.0004 | **+0.0061** | **+0.0086** |
| R2: ens - XGB (lo) | **+0.0022** | **+0.0047** | **+0.0135** |

**R2 is the finding**: exp 52 showed single-seed CNN-vs-XGB gaps are seed noise (7/10,
7/10, 8/10 sign reproduction, means ~0), but hinted the 10-seed ensemble recovers a real
edge; this experiment confirms it with proper paired bootstraps - CI-positive over tuned
XGBoost in all three biosamples. Averaging ten seeds of the same small CNN beats
every single-seed configuration the programme has trained, at ~10x the inference cost
of one model.

**R1 nuance (documented)**: against the *oracle* best seed (precommitted as argmax
matched AUROC), the ensemble wins 2/3 - T cell misses by 0.0004, exactly the oracle-peek
penalty you expect when one seed of ten lands high by chance. Against the
*validation-selected* seed (the deployable comparison), the ensemble is 3/3 positive
(lo +0.0025/+0.0073/+0.0086): in practice you cannot pick the oracle seed, so the
ensemble is the better configuration everywhere.

**R3 (reported): averaging buys accuracy, not invariance.** The ensemble's
full-minus-matched gap is essentially the single-seed mean, slightly below in all three
biosamples (0.1448/0.0980/0.0807 vs seed means 0.1460/0.0997/0.0817) - variance reduction
sharpens the composition signal as much as the arrangement signal.

## Reading

This closes the small-model leaderboard question the synthesis posed: the best
CNN-side configuration at matched composition is the 10-seed ensemble (0.750-0.779),
still below the hybrid/residual stacks of exp 63/43 (~0.777-0.796) and far below Sei and
AlphaGenome - and unlike them it needs no pretraining. Exp 42 (data+filters needed),
exp 52 (single seeds are noise) and this experiment together give the manuscript a
complete, honest account of what it takes for a from-scratch model to beat tuned k-mers:
volume, capacity, and ten seeds.

Compute: ~3.7 t4-hours (~$1.5), within the $3 cap. Write-up: this file; run record
`experiments/runs/20261224_irg-68-ensembles/`.
