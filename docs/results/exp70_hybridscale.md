# Hybrid (6-mer | CIM z-features) scaling curve (experiment 70)

Status: **complete.** Precommitted design and rules: `docs/research/exp70_plan.md`
(plan PR #264, script PR #265). Jobs: exp70-full x3 (tcell 38m, k562 48m, GM12878 1h03m),
all COMPLETED. Numbers from `PxALabs/irg-cim-runs/exp70_{bio}.json` (verified: the
100%-seed-0 cells reproduce exp 63's matched AUROCs to 4 decimals in all three
biosamples).

## Result: **R1 = PASS in 3/3 — the CIM-feature edge is volume-robust; R2 = the edge
SHRINKS with volume (largest in the low-data regime).**

Hybrid-minus-kmer matched AUROC margins, seed 0, by train fraction:

| biosample | 1% | 3% | 10% | 30% | 100% |
|---|---|---|---|---|---|
| T cell | **+0.0506** | +0.0420 | +0.0330 | +0.0188 | +0.0156 |
| K562 | **+0.0291** | +0.0136 | +0.0130 | +0.0135 | +0.0073 |
| GM12878 | **+0.0529** | +0.0346 | +0.0197 | +0.0176 | +0.0143 |

All 15 (biosample, fraction) cells have paired-bootstrap lower bounds above 0 (B=2000,
seed 0); the seed spread confirms (margins across seeds 0/1/2 stay positive everywhere:
+0.027..+0.056 at 1%, +0.006..+0.018 at 100%). The exp-63 edge never disappears, at any
volume, in any biosample.

**R2 (precommitted trajectory rule): SHRINKS in all three** - margin(100%) minus
margin(1%) = -0.035 / -0.022 / -0.039. The named-motif features help most exactly where
k-mers are weakest: at 1% of the training data the hybrid edge is +0.029..+0.053,
three to four times its full-volume size.

## Reading

This is the practically useful form of the programme's interpretable-model result.
Exp 63 established that CIM's z-features add signal k-mers lack (+0.007..+0.020 at full
volume); exp 70 shows the edge is a *low-data asset*: it is largest when training data
is scarce and compresses toward the exp-52 noise floor as volume grows, but never
vanishes. For the manuscript this upgrades the hybrid from "a configuration that wins
everywhere" to "a configuration that wins most where labelled data is expensive" - the
regime where an interpretable motif-based representation is most worth having, and a
concrete answer to "when would you use CIM features in practice".

Deviations (documented): plan and script merged as separate PRs, both before any full
run; z-features use the seed-0 CIM for every cell (compute-once design; seeds 1/2 vary
subsample + booster seed only); searches do not re-predict on test - refits produce all
reported predictions.

Compute: ~2.5 t4-hours (~$1.3), well under the $4 cap. Write-up: this file; run record
`experiments/runs/20261224_irg-70-hybridscale/`.
