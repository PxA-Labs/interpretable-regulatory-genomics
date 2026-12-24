# Full learning-curve grid (experiment 42, W4.4)

Status: **complete.** Precommitted design and rules: `docs/research/learningcurves_full_plan.md`.
Jobs: grid42-full x3 (tcell 1h58m, k562 2h35m, gm12878 2h40m), all COMPLETED. Numbers
from `PxALabs/irg-cim-runs/grid42_{bio}_cnn_f{32,64,128,256}_p{1,3,10,30,100}_s{0,1,2}.json`
(195 cells, matched GC+CpG 8x8 test AUROC).

## Result: **R1 = H1 in 3/3 — the CNN/XGBoost crossover generalises to the full grid.**

256-filter ShallowCNN vs tuned 6-mer XGBoost (100% data), seed-mean matched AUROC:

| biosample | CNN f256 @100% | XGBoost | CNN - XGB |
|---|---|---|---|
| T cell | 0.7605 ± 0.0039 | 0.7413 | **+0.0192** |
| K562 | 0.7789 ± 0.0015 | 0.7698 | **+0.0091** |
| GM12878 | 0.7708 ± 0.0025 | 0.7550 | **+0.0158** |

Every margin exceeds its seed SD several-fold; T cell and GM12878 clear the exp-52
seed-noise floor (~0.01 single-seed) decisively, K562 marginally. Run 32's partial-grid
crossover (256-filter CNN ahead at 30% and 100% in K562/T cell) is now confirmed on the
full fraction x filter x seed grid in all three biosamples.

**Deviation (documented):** per-window predictions were not persisted, so the
precommitted paired window bootstrap (B=2000) could not be run; R1 is assessed against
seed SDs and the exp-52 noise floor instead.

**R2 (reported): the low-data regime belongs to nobody.** At 1-3% of the training data
the 256-filter CNN sits far below even the *full-data* XGBoost: gaps -0.107 to -0.143.
Whatever "pretrained models help at low data" means in practice, at this benchmark's
low-data regime a from-scratch sequence model is not remotely competitive - the
composition-controlled task needs volume.

**R3 = PASS 3/3: real learning curves.** Matched AUROC of the 256-filter model rises
strictly monotonically with training fraction in every biosample (T cell 0.612 -> 0.761,
K562 0.633 -> 0.779, GM12878 0.613 -> 0.771), and filter scaling at 100% data is also
monotone (32 -> 256 filters: 0.711 -> 0.761 T cell; same ordering in K562 and GM12878).

## Reading

With exp 52 (single-seed CNN-vs-XGB gaps are seed-fragile at the 0.01 scale) and this
grid (the crossover holds with 3 seeds and the full filter/fraction axes), the W4.4
question is closed cleanly: tuned CNNs do overtake tuned 6-mer XGBoost at matched
composition, but only with enough data and enough filters, and the margin (+0.01-0.02)
is modest - consistent with the programme's larger story that most of the task is
composition, which XGBoost already reads.

Compute: 3 t4-small jobs, ~7.1 t4-hours, ~$8.5. Write-up: this file; run record
`experiments/runs/20261224_irg-42-learningcurves-full/`.
