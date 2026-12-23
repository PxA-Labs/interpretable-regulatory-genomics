# Cross-cell AlphaGenome conditioning (experiment 48)

Status: **complete.** Precommitted design and rules: `docs/research/exp46_48_plans.md` #48.
Jobs: ag48-full x3 (tcell `6b2c371db24e6835cb623a68`, k562 `6b2c371fb24e6835cb623a6a`,
gm12878 `6b2c3721b24e6835cb623a70`), all COMPLETED. Numbers from
`PxALabs/irg-alphagenome-scores/{bio}_crosscell_scores.csv` (same matched test windows
as exp 40).

**Caveat first:** same pretraining-overlap caveat as exp 40 — AlphaGenome has seen these
chromosomes and marks during pretraining; margins are upper bounds on deployable skill.

## Result: **R1 = H1 in 3/3 — cell-type conditioning survives composition control.**

Within-cell minus best-cross-cell matched AUROC (paired window bootstrap B=2000, seed 0):

| biosample | within | best cross | margin | 95% CI |
|---|---|---|---|---|
| T cell | 0.978 | 0.972 (GM12878 term) | **+0.0061** | [+0.0040, +0.0084] |
| K562 | 0.972 | 0.911 (GM12878 term) | **+0.0614** | [+0.0573, +0.0657] |
| GM12878 | 0.986 | 0.866 (K562 term) | **+0.1203** | [+0.1152, +0.1251] |

AlphaGenome knows *whose* element it is looking at: the own-cell ontology term beats the
best other-cell term in all three biosamples, all intervals positive.

Two nuances matter more than the verdict:

1. **Conditioning is real but thin.** Cross-cell scores remain very high (0.83-0.97): most
   of AG's accessibility prediction is cell-agnostic at this 1kb-window scale. The
   conditioning adds +0.006 (T cell) to +0.12 (GM12878) AUROC. The earlier H1s in this
   programme were about composition; this one shows a *second, orthogonal* signal axis
   (cell identity) that a composition-only model cannot have.
2. **The contrast concentrates where specificity is expected.** On run-19 D1 windows
   (cCRE present in exactly one biosample), the within-minus-best-cross contrast exceeds
   the non-D1 contrast in 3/3 biosamples:

| | D1 windows | non-D1 windows |
|---|---|---|
| T cell (n 1324) | **0.382** | 0.322 |
| K562 (n 2546) | **0.410** | -0.224 |
| GM12878 (n 2608) | **0.193** | -0.508 |

**R2 (reported): ordering agreement with run 19.** AG's pairwise confusability (smaller
within-minus-cross gap = more confusable) ranks GM12878-vs-T as the most confusable pair
(mean gap 0.079) and K562-vs-T as the least (0.101); run 19's zero-shot models rank the
same way (GM-vs-T AUROC 0.662 lowest, K562-vs-T 0.768 highest). Rank agreement +1.0 over
three pairs — consistent, but n=3, so weak evidence.

Deviations (documented): variant-scoring part (b) skipped per the plan's own fallback
("else skip (b) and record it") — no rsID overlap table was available in-job; R2
implemented as ordering agreement over the three biosample pairs rather than a per-window
correlation (run 19 per-window scores were not redistributed to this split).

Compute: 3 t4-small jobs, ~4.6h wall, ~$2.1 credits (API-bound). Write-up: this file;
run record `experiments/runs/20261224_irg-48-ag-crosscell/`.
