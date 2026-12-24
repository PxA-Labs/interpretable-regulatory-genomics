# The 39–67 programme: synthesis

Written 2026-12-24 after the last fleet (experiment 44) landed. Every claim below traces
to a precommitted decision rule in `docs/research/*.md`, applied to run records in
`experiments/runs/` and results in the private HF repos (`PxALabs/irg-cim-runs`,
`irg-cim-models`, `irg-alphagenome-scores`, `irg-multitrack-labels`). Per-experiment
write-ups: `docs/results/`. Tracker: `docs/research/experiment_programme_tracker.md`.

Scope: 28 numbered experiments (+ the exp 45 rerun, in flight) on the ENCODE cCRE
benchmark (T cell, K562, GM12878; GC+CpG 8x8 matched test sets; chromosome split),
executed for roughly $55 of Hugging Face Jobs compute.

## 1. Who beats tuned 6-mer XGBoost at matched composition?

The benchmark's core question. Tuned XGBoost on 6-mer counts is the bar every model must
clear once composition is controlled away (matched AUROC 0.741 / 0.768 / 0.755).

| Model | T cell | K562 | GM12878 | Verdict |
|---|---|---|---|---|
| CIM (39) | 0.700 | 0.678 | 0.711 | R1 H0 3/3 (-0.04..-0.07) |
| CIM-2, shuffle-null (46) | 0.695 | 0.682 | 0.697 | R1 H0 3/3 (worse) |
| CNN f256 @100% data (42) | 0.761 | 0.779 | 0.771 | R1 H1 3/3 (+0.009..+0.019) |
| Hybrid [6-mer \| CIM z] (63) | ~0.759 | ~0.776 | ~0.771 | R1 H1 3/3, all 9 cells CI-positive |
| Caduceus frozen-emb XGB (47 baseline) | 0.705 | 0.734 | 0.720 | below 6-mer XGB |
| Fine-tuned Caduceus (47) | 0.665 | 0.722 | 0.700 | R1 H0 3/3 - fine-tuning hurts |
| C2 + residual CNN (43) | 0.777 | 0.796 | 0.795 | R2 PASS 3/3 (+0.014..+0.021 over C2) |
| Sei (66) | - | - | - | R1 PASS 3/3 (+0.055..+0.137) |
| **AlphaGenome (40)** | **0.954** | **0.957** | **0.980** | **R1 H1 3/3 (+0.189..+0.222)** |

Two families clear the bar from scratch at small scale (CNN with data+filters; hybrid
k-mer+motif features), and the best small-model configuration the programme found is the
C2 + residual CNN stack (~0.78-0.80). Everything pretrained either helps only frozen
(Caduceus), helps at scale (Sei, AlphaGenome), or not at all (toy SSL, 60).

## 2. Can a small model be made composition-invariant? No - and that is now a theorem of this benchmark, not a failure

Four independent attempts, four precommitted failures:

- **Architectural standardisation** (39, R2 FAIL): invariance gaps 0.09-0.16 despite
  composition-standardised inputs.
- **Shuffle-null standardisation** (46, R2 FAIL on the 0.03 bar): standardising each motif
  score against K=8 same-sequence dinucleotide shuffles halves every gap (0.037-0.098,
  all CI-positive improvements) and still leaves them 3-10x above the bar - by the plan's
  own precommitted language, motif-level composition invariance is **not achievable by
  score standardisation at all**.
- **The channel vs the gap** (50, R1 PASS 3/3): a GRL adversary can recover GC from CIM's
  features (R^2 0.53-0.86) but essentially none from CIM-2's (<=0.04) - the standardisation
  provably removes the recoverable composition channel while classification is preserved,
  **and the invariance gap still does not close**. Composition reliance is not a leak to
  be plugged; it is signal the models use.
- **Multi-track supervision** (41, R1 H0 + R2 FAIL) and **toy SSL** (60, R1 H0): neither
  AlphaGenome-style multi-task heads nor small-scale masked-LM pretraining moves the gap.

**Only very-large-scale pretraining passes**: AlphaGenome's full-minus-matched gaps are
0.024/0.015/0.007 - the first score to clear the 0.03 bar (40) - while Sei, which beats
XGBoost by +0.06-0.14, fails the same bar (66). The R4 probe sharpens what "passing"
means: a composition-only model still decodes AlphaGenome's *score level* at 0.72-0.83
AUROC, but its *within-matched-set ranking* is invariant. Invariance is a property of the
ranking, not of the score - and it is bought with scale (100k windows of SSL buys
nothing; genome-scale pretraining buys 0.007).

## 3. Is there signal beyond composition? Yes - three specific, attributable pieces

The programme's positive results, all CI-positive under the matched protocol:

1. **Conserved bases** (54, R1 PASS 3/3): masking each window's 100 highest-phyloP bases
   (composition-preserving) drops matched AUROC by 0.04-0.09 for both CNN and CIM -
   the first time a matched-set signal component is *attributable* to something specific.
2. **Named-motif features** (63, R1 H1 3/3): CIM's 128 z-features add +0.006..+0.020 over
   6-mers as XGBoost columns in all nine (biosample, seed) cells. CIM is not a better
   classifier than k-mers, but it is a better *representation* - reframed from
   "competitive baseline" to "complementary feature set".
3. **Residual complementarity** (43, R2 PASS 3/3): a CNN trained on the Caduceus-stack's
   residuals adds +0.014..+0.021 everywhere, while the Caduceus embedding itself adds
   nothing as a third expert (R1 H0, consistent with run 38).

Plus **cell identity** (48, R1 H1 3/3): AlphaGenome's own-cell ontology term beats the
best other-cell term by +0.006..+0.120 - a second signal axis composition cannot
explain, though cross-cell scores stay high (0.83-0.97): conditioning is real but thin.

## 4. The benchmark polices itself: methodology findings

- **Seed noise** (52): no headline CNN-vs-XGB gap is stable at the >= 9/10 seed-pair bar;
  single-seed comparisons under ~0.01 AUROC under-resolve. CNN init variance dominates
  XGB resampling variance 1.5-3x.
- **Assignment noise** (44, correction to run 31): five redraws of the cluster-control
  assignment, both models retrained per draw - zero of 15 draws CI-positive anywhere.
  Run 31's "+0.016..+0.028 survives a cluster resplit" is an assignment artefact; the
  mechanism (size/positive-count stratification leaves the label-cluster-size mix free)
  is documented in the repro record. The claim now reads "under the original assignment".
- **Contamination routes** (65) quantified (largest route 3.6-5.0% of negatives,
  +0.007..+0.012 AUROC) and **contextual bias** (67, R1 H0 3/3: position-band
  decodability 0.018-0.022) measured for the Caduceus embeddings the LM line uses.
- **Hard negatives hurt everywhere** (53: -0.05..-0.13 in all 9 cells, 3 model families);
  **weak labels do not scale** (51: pools cap below 3x-10x, no gain at achievable
  volumes); **planted spacing is unlearnable** by the pair head (49, +0.0000 at every
  spacing); **1 kb already saturates context** for the CNN (61, only XGB gains slightly
  from 2 kb).
- **Interpretation stability** (57, R1 PASS decisively): CIM's contribution decomposition
  is far more seed-stable than gradient attribution - the interpretation-by-construction
  argument survives its own stress test. **Calibration** (59) passes on the full grid
  (>= 7.3/10 planted motifs recovered at the weakest cell). **Methylation** (55, R1 H1 on
  both available biosamples) is a third composition axis worth matching on. **Functional
  overlays** (56): STARR overlap shows an XGB/CIM edge; CRISPRi nobody beats base rate.
  **MIT-style probes** (64, R1 FAIL 3/3): all models are composition-dominated by that
  test. **Joint multi-biosample CIM** (62): never worse, slightly better than
  per-biosample CIM.

## 5. What this means for the manuscript

1. The matched-composition protocol is the paper's instrument, and the programme now
   also measures the *instrument*: seed noise (52), assignment noise (44), contamination
   (65) and pretraining overlap (stated caveats, 37/40/47/66) all have quantified error
   bars. Claims should be stated with those bars.
2. The central result is a clean two-sided story: **almost nothing small beats tuned
   k-mers at matched composition, and nothing small can be made invariant - while
   AlphaGenome achieves both at once.** The benchmark separates scale from architecture.
3. The interpretable-model contribution survives as a representation result (63) with a
   stability result (57), not as a classifier result (39).
4. Two earlier-manuscript claims need edits: run 31's cluster residual (44, corrected)
   and any single-seed CNN-vs-XGB gap below 0.01 (52).

## Costs and artefacts

~$55 of credits (largest single experiment: the 42 grid, $8.5; ~$5 total waste from
OOMs/failed fleets, all diagnosed in the tracker). All 195+ result JSONs, 276 model
files and 4 README'd result repos are on the Hub (private). Job IDs, runtimes and
actual costs per experiment: `docs/research/experiment_programme_tracker.md`.

*Experiment 45 (shuffle-ladder multi-seed) completed its approved rerun after the
original fleet's coordinate bug was diagnosed and fixed: R1 PASS in 3/3 biosamples,
every seed - the CNN loses 14-25% of its above-chance matched signal to
k-mer-count-preserving shuffles while tuned XGBoost loses exactly 0%, so the
"arrangement, not composition" claim holds with seed uncertainty removed, and the
CNN's matched edge over k-mers is entirely arrangement signal (at kmer6 it falls below
the XGBoost baseline). This closes the ladder result the invariance thread was
missing: the beyond-composition signal the matched protocol measures is
arrangement-shaped.*
