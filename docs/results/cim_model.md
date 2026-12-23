# CIM: a composition-invariant motif-syntax model under the shortcut-controlled benchmark (experiment 39)

Status: **complete.** Run record: `experiments/runs/20261213_irg-39-cim/`. Precommitted design and rules:
`docs/research/cim_model_plan.md`. Models and result JSONs: `PxALabs/irg-cim-models`,
`PxALabs/irg-cim-runs` (private). All numbers below are copied from the run JSONs.

## Design (as precommitted)

128 strand-symmetric motif filters of width 19 (64 JASPAR-seeded, anchored), per-sequence
composition standardisation (z-max of each motif's own score distribution), exact logit
decomposition (bias + 128 motif terms + 8 low-rank pair terms), 3 seeds, GC+CpG 8x8 matched
test AUROC as the primary metric, tuned 6-mer XGBoost (32-trial validation search, as in the
stage-1b LM probes) as the baseline, paired window bootstrap (B=2000, seed 0) for R1.

## Results

**R1 (beats tuned XGBoost at matched composition): H0 in all three biosamples.**

| biosample | CIM matched AUROC (mean of seeds 0/1/2) | tuned XGBoost 6-mer | R1: CIM - XGBoost [95% interval] |
|---|---|---|---|
| T cell | 0.6978 | 0.7407 | **-0.0429** [-0.0528, -0.0334] |
| K562 | 0.7025 | 0.7694 | **-0.0675** [-0.0757, -0.0591] |
| GM12878 | 0.7120 | 0.7550 | **-0.0431** [-0.0512, -0.0351] |

A structurally interpretable, composition-standardised motif model does **not** beat a tuned
k-mer baseline at matched composition, in any biosample.

**R2 (invariance by construction): FAIL.** Full-minus-matched AUROC gaps: T cell 0.163,
K562 0.122, GM12878 0.091 - all far above the 0.03 bar. Standardising each motif score against
the sequence's own score distribution removes the per-motif score level but not the
composition signal carried by *which* motifs fire (GC-rich motifs fire in GC-rich sequences
regardless of per-sequence scaling). Invariance must be tested, not asserted from the
architecture; this is now demonstrated on a model designed to have it.

**R3 (interpretability): PASS.** Seeded filters stay at a median Pearson correlation of
0.998-0.999 with their JASPAR seeds after training (bar: 0.7). The GM12878 model's top
positive contributors include SPI1/PU.1 (MA0080.7, +2.68 mean contribution), the canonical
B-lymphoid factor; it is absent from K562's top contributors. Interpretation-by-construction
works: the logit is an exact sum of named terms and the names stay meaningful.

**R4 (ablations, seed 0): the standardisation does not help either metric.**
- `nostd` (raw max scores) is slightly *better* on matched AUROC: +0.003 (T cell), +0.005 (K562),
  +0.015 (GM12878), and has a *smaller* full-minus-matched gap.
- `nopair` (linear head) equals `full` within 0.001 matched AUROC everywhere: the pairwise
  syntax head is neutral at this scale, consistent with the planted-grammar finding that k-mer
  features cannot encode spacing but this benchmark does not reward encoding it.

## What this adds to the project

1. The negative R1 is informative, not a failure of protocol: an exact-decomposition motif model
   with 3x fewer effective free parameters lands 0.04-0.07 below tuned XGBoost at matched
   composition, consistent with the repo's finding that matched-set signal is spread over many
   weak k-mer features rather than a few strong motifs.
2. R2 is the first direct demonstration in this benchmark that architectural composition controls
   (as opposed to test-set matching) do not automatically deliver invariance.
3. R3 shows the interpretability half of the design goal is achievable: seeded, anchored, named
   motif terms with SPI1 recovered in the right cell type - a contrast with the 0.4%
   filter-to-motif yield of post-hoc analysis on CNNs.

## Threats to validity

- One architecture, one width, one rank; no search (fixed before the run, see the plan). H0 is
  about *this* design, not about interpretable motif models in general.
- The seed-anchor penalty (weight 1.0) keeps seeded filters near JASPAR by construction; their
  contributions are named but not necessarily causal.
- cCRE labels are consortium annotations with known circularity; all conclusions inherit that.
