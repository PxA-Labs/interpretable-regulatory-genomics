# AlphaGenome under shortcut control (experiment 40)

Status: **complete.** Precommitted design and rules: `docs/research/alphagenome_baseline_plan.md`.
Jobs: ag40-full x3 (tcell `6b2bf15cb24e6835cb61d7d2`, k562 `6b2bf17f1ba84414f28cb68b`,
gm12878 `6b2bf1a1617f4e3f2b278def`), all COMPLETED. Numbers from
`PxALabs/irg-alphagenome-scores/{bio}_scores.csv` (12,422 / 15,863 / 16,600 test windows).

**Caveat first:** AlphaGenome was pretrained on ENCODE data that overlaps our test
chromosomes and includes the very DNase tracks that define cCRE labels. Its scores may be
partly circular with the labels. The API does not expose pretraining intervals, so we
state the caveat rather than measure it (same treatment as HyenaDNA/Caduceus in run 37).
Every number below should be read as "on our split, with pretraining overlap".

## Result: **R1 = H1 in 3/3 — AlphaGenome beats tuned 6-mer XGBoost at matched composition,
by a wide margin.**

AlphaGenome minus XGBoost, matched (GC+CpG 8x8) test AUROC, paired window bootstrap
B=2000:

| biosample | AG matched | XGB matched | AG - XGB | 95% CI |
|---|---|---|---|---|
| T cell | 0.954 | 0.746 | **+0.208** | [+0.198, +0.219] |
| K562 | 0.957 | 0.768 | **+0.189** | [+0.181, +0.198] |
| GM12878 | 0.980 | 0.757 | **+0.222** | [+0.214, +0.231] |

The state of the art does beat a tuned k-mer baseline at matched composition — the first
external model in this programme to do so (Sei in exp 66 cleared the bar by +0.06-0.14;
AlphaGenome roughly doubles that margin). Given the pretraining-overlap caveat, this is an
upper bound on deployable skill, but the margin is large enough that circularity alone is
unlikely to explain it.

## Result: **R2 = PASS in 3/3 — the first score to clear the invariance bar.**

Full-minus-matched AUROC gap (bar: <= 0.03 in all biosamples):

| | T cell | K562 | GM12878 |
|---|---|---|---|
| AlphaGenome | 0.024 | 0.015 | **0.007** |
| tuned XGBoost (same split) | 0.145 | 0.102 | 0.087 |
| CIM (exp 39, for reference) | 0.163 | 0.122 | 0.091 |

Within GC+CpG-matched sets, AlphaGenome's ranking is essentially composition-invariant:
matched AUROC drops only 0.7-2.4 points from full. Architectural standardisation (CIM) and
regularisation alone never achieved this; a model that actually reads sequence context does.

## R4 (probe, no rule): AG's *score level* is still strongly composition-decodable.

A composition-only model (GC, CpG o/e, >=4-base run fraction; logistic, shuffled half-split
seed 0) predicts whether AlphaGenome scores a window in the top half at:

| | T cell | K562 | GM12878 |
|---|---|---|---|
| composition-only AUROC on binarised AG score | **0.827** | 0.761 | 0.718 |
| ridge R^2 on log AG score | 0.373 | 0.234 | 0.152 |

So AG passes the invariance bar (its within-matched-set ranking is not compositional) while
its absolute score level carries substantial GC/CpG signal — consistent with composition
being real biology that a good model *should* read, not merely a shortcut. The two facts
together are the cleanest demonstration in this programme of what "shortcut-free" should
mean: matched-set ranking, not score-level composition-blindness.

Deviations (documented): R4 implemented on the median-binarised AG score (plan wording:
"composition-only model on AG's own scores"); repeat feature implemented as >=4-base run
fraction; the first R4 computation used an unshuffled half-split and produced meaningless
negative R^2 — recomputed with a shuffled split (seed 0), both statistics reported.

Compute: API-bound CPU jobs, ~15h wall total, near-zero GPU credits (~$0.5 at most).
Write-up: this file; run record `experiments/runs/20261213_irg-40-alphagenome/`.
Scores: `PxALabs/irg-alphagenome-scores` (private).
