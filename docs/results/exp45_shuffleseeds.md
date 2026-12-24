# Shuffle-ladder multi-seed (experiment 45, rerun)

Status: **complete (rerun).** Precommitted design and rules:
`docs/research/shuffle_seeds_plan.md`. Jobs: exp45r-full x3 (tcell 49m, k562 59m,
GM12878 1h17m), all COMPLETED. Numbers from `PxALabs/irg-cim-runs/{bio}_shuffleseeds.json`
(overwritten by the rerun; the first fleet's outputs were invalid - see History).

**History:** the original fleet (2026-12-23) scored the wrong windows - the ladder's
index mask was test-subset-relative but indexed the full-table sequence list, so
train/val windows were scored against matched-test labels (both families read ~0.47
AUROC at every level and the loss guard fired, leaving R1 uncomputable). The one-line
fix is committed (PR #231); this rerun was approved by the maintainer and the smoke
verified the fix (families score independently; XGBoost's 6-let invariance is exactly
zero, by construction).

## Result: **R1 = PASS in 3/3, every seed - "arrangement, not composition" holds with
seed uncertainty removed.**

Destroying 6-mer arrangement (exact k-mer counts preserved) costs the CNN 14-25% of its
above-chance matched signal and costs tuned XGBoost exactly nothing:

| biosample | CNN original -> kmer6 | CNN 6-let loss (seeds 0/1/2) | XGB 6-let loss | R1 margin (min over seeds) |
|---|---|---|---|---|
| T cell | 0.744-0.748 -> 0.690-0.695 | 20.4 / 21.1 / 23.3 % | 0.0 % | **20.4 pp** |
| K562 | 0.766-0.770 -> 0.711-0.728 | 17.7 / 14.2 / 21.0 % | 0.0 % | **14.2 pp** |
| GM12878 | 0.759-0.760 -> 0.694-0.699 | 25.1 / 23.2 / 25.0 % | 0.0 % | **23.2 pp** |

Every seed in every biosample clears the precommitted 10 pp bar; the minimum margin
(14.2 pp, K562 seed 1) is 42% above it. Run 14's single-seed qualitative claim is now
multi-seed and quantitative.

Two sharpenings worth carrying into the manuscript:

1. **The CNN's matched edge over k-mers is entirely arrangement.** At kmer6 the CNN
   falls *below* the XGBoost baseline (e.g. T cell 0.694 vs 0.741): whatever the CNN
   adds over 6-mer counts at matched composition (exp 42: +0.01-0.02 AUROC) is
   arrangement signal, none of it survives arrangement destruction.
2. **The block-shuffle bound is confirmed.** 100-bp block shuffles (base multiset
   preserved) cost every model and seed less than 0.010 AUROC (CNN 0.0039-0.0082, XGB
   0.0034-0.0057; 1.3-3.3% of above-chance signal) - the published bound holds
   multi-seed, and coarse context order does not carry the signal the way k-mer
   arrangement does.

## Relation to the programme

This is the ladder result the invariance thread (exps 39/46/50) was missing: those
experiments asked whether models can be made *not to use* composition and answered no;
experiment 45 asks whether the matched signal that remains is *arrangement* and answers
yes, decisively. Combined with exp 42 (CNN > XGB needs data + filters) and exp 63 (CIM's
named-motif features add signal k-mers lack), the small-model story is now coherent:
the beyond-composition signal is real, it is arrangement-shaped, and the benchmark
measures it.

Compute: rerun ~3.1 t4-hours (~$1.24); the original invalid fleet (~$1.3) is recorded as
waste. Write-up: this file; run record
`experiments/runs/20261224_irg-45-shuffleseeds/`.
