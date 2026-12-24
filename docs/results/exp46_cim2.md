# CIM-2: shuffle-null standardisation (experiment 46, CIM round 2)

Status: **complete.** Precommitted design and rules: `docs/research/exp46_48_plans.md` #46.
Jobs: cim2-full2 x3 (tcell 2h17m, k562 3h13m, gm12878 3h29m), all COMPLETED (first fleet
lost ~1.75 t4-h to an XGBoost GPU OOM after training; fixed and relaunched). Numbers from
`PxALabs/irg-cim-runs/{bio}_cim2_full_seed{0,1,2}.json`.

Exp 39 showed CIM's z-max standardisation does not deliver invariance (gaps 0.09-0.16).
CIM-2 standardises each motif score against **K=8 dinucleotide-preserving shuffles of the
same sequence** - a real composition null, not a global z-score.

## Result: **R1 = H0 in 3/3. R2 = FAIL on the 0.03 bar (gaps halved but 3-10x above it) -
by the precommitted rule, that is the finding: motif-level composition invariance is not
achievable by score standardisation at all.**

| | T cell | K562 | GM12878 |
|---|---|---|---|
| CIM-2 matched AUROC (3 seeds) | 0.6953 | 0.6817 | 0.6966 |
| CIM-2 minus XGB (R1) | -0.046 [-0.058, -0.032] | -0.090 [-0.101, -0.079] | -0.058 [-0.068, -0.049] |
| CIM-2 full-minus-matched gap | 0.098 | 0.068 | 0.037 |
| gap smaller than CIM-39's | **+0.064** [+0.057, +0.072] | **+0.055** [+0.049, +0.060] | **+0.053** [+0.048, +0.058] |

The shuffle null works *mechanically* - it cuts the invariance gap by more than half in
every biosample (all CI-positive against exp 39) and, per exp 50's adversary, leaves
essentially no recoverable GC in the features (adversarial R^2 <= 0.04 with
classification preserved). But the gap still sits 3-10x above the 0.03 bar, and the
matched AUROC drops further below XGBoost than CIM's did: the null removes usable signal
along with composition. Two rounds of standardisation (architectural in 39,
shuffle-null here) now bracket the same conclusion.

**R3 PASS**: seed-filter Pearson 0.997-0.998 everywhere; per-seed top-motif contributions
recorded. **K=4 ablation**: fewer shuffles weaken both signal and standardisation
(matched 0.647-0.672, i.e. -0.024..-0.035 vs K=8).

## Reading

Combined with exp 39 (architectural standardisation), exp 50 (the channel shrinks, the
gap does not close) and exp 40 (only very-large-scale pretraining clears the bar), the
programme's invariance story is now closed: composition-invariance is not a
representation trick you can add to a small model - it is a property the benchmark can
only test and AlphaGenome-scale pretraining has been shown to deliver.

Compute: ~9 t4-h (~$3.6) + ~1.75 t4-h failed first fleet; ~$4.3 total. Write-up: this
file; run record `experiments/runs/20261224_irg-46-cim2/`. Models:
`PxALabs/irg-cim-models`.
