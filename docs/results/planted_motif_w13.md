# W1.3 - Calibrating the filter-to-JASPAR matcher with planted motifs (notebooks 20 and 20b)

Run record: `experiments/runs/20261203_irg-20-planted-motif-calibration/`. Question: notebook 10 found that 16 of 3,699 first-layer CNN filters (0.4%) match a JASPAR 2024 motif at BH q < 0.05. How much of that is a property of the models, and how much a ceiling of the matcher?

## Design (written before the run; see the notebook-20 header)

- Real background, synthetic task: label-0 windows (1,000 bp) of the GC/CpG-matched T-cell table, train/val splits only. A random half of the windows receives planted JASPAR 2024 CORE vertebrate NR motifs (label 1); the other half is untouched. Both halves come from the same pool, so composition is matched by construction; measured validation GC differs between classes by at most 0.0054 in absolute value (9 of 21 models exceed 0.003; `models_summary.csv`).
- Library: 10 motifs per seed (3 seeds), width 8-16, pairwise matcher score < 0.6. Each motif is planted independently in a positive window with probability RATE (1%, 5%, 20%), random position and strand, instance bases sampled from the motif probabilities raised to STRENGTH (1.0 = the JASPAR matrix; 0.5 = flattened). Plus a NULL condition (labels independent of sequence). 21 ShallowCNN models (128 filters, k = 15), 20,000 train and 6,000 validation windows.
- Matcher: the notebook-10 statistic, shuffle null (200 shuffles per motif) and BH, unchanged. "Family" of a planted motif = JASPAR motifs with matcher score >= 0.8 against it (median family size 12 over the 30 planted motifs in `recovery_per_motif.csv`, range 1-89; the notebook-20b log line reports a median of 14, a population not identifiable from the committed CSVs, because low-information motifs correlate with many others). A motif is "recovered" if some filter has q < level against some family member; "exact" requires the planted motif itself.
- Cheaper design chosen over planting into the real-label task and retraining the notebook-07 models: it answers the same matcher question, has known ground truth, and costs minutes. Tomtom was not run (no verified offline MEME suite), so there is no comparison with an established matcher.

## Results (all numbers read from `results/kernel20b/*.csv`; 3 seeds x 10 motifs = 30 pairs per condition)

CNN validation AUROC on the planted task, and recovery of planted motifs by the unchanged matcher:

| rate | strength | CNN val AUROC | family q<0.01 | family q<0.05 | family q<0.2 | exact q<0.05 |
|---|---|---|---|---|---|---|
| 1% | 1.0 | 0.495 | 0 | 0 | 0 | 0 |
| 1% | 0.5 | 0.502 | 0 | 0 | 0 | 0 |
| 5% | 1.0 | 0.555 | 10% | 13% | 33% | 10% |
| 5% | 0.5 | 0.512 | 0 | 0 | 0 | 0 |
| 20% | 1.0 | 0.822 | 17% | **67%** | 93% | 57% |
| 20% | 0.5 | 0.631 | 7% | 13% | 30% | 7% |

Filter-level view (filters with at least 30 windows, pooled over 3 models; compare with 16/3,699 = 0.4% in notebook 10):

| condition | filters | significant q<0.05 | share | q<0.01 |
|---|---|---|---|---|
| null (random labels) | 384 | 0 | 0.0% | 0 |
| 1% (both strengths) | 765 | 0 | 0.0% | 0 |
| 5%, strength 0.5 | 375 | 0 | 0.0% | 0 |
| 5%, strength 1.0 | 354 | 10 | 2.8% | 2 |
| 20%, strength 0.5 | 347 | 12 | 3.5% | 3 |
| 20%, strength 1.0 | 367 | 94 | 25.6% | 11 |

In the 20%/1.0 models, 9 of the 94 significant filters match only motifs outside every planted family ("off-target"; many are probably close relatives of planted motifs below the 0.8 family threshold, not checked). Oracle (matcher applied directly to the sampled instances of the 20% models, no CNN): recovery at q < 0.05 is 30/30 at strength 1.0 and 24/30 at strength 0.5 (exact and family agree); these q values are less penalised than CNN-filter q values (few tests per batch), so it is a ceiling for the statistic, not a like-for-like comparison.

## Precommitted rule

Evaluated at 20% / 1.0 (mean validation AUROC 0.82, above the 0.60 gate): recovery at q < 0.05 is 66.7% (>= 50%) and the null-model filter false-positive rate is 0/384 (<= 5%). **Verdict: H1 (the matcher is sensitive to strongly planted motifs).** The exact-motif recovery (56.7%) also clears the 50% bar. Recovery varied across seeds (5, 7 and 8 of 10 motifs), so the margin over 50% is not large: the family-based figure rests on 30 pairs and a loose family threshold, and unrecovered motifs at q just above 0.05 (0.055-0.072) are in the list. The rule says nothing about the other conditions; the 5%/1.0 (AUROC 0.555) and the 1% models did not clear the learnability gate for a clean verdict.

## What this says about notebook 10

- The matcher is not blind: given a motif in 20% of positive windows at full JASPAR strength, a CNN learns it and the matcher finds it for about two-thirds of motifs at q < 0.05, with no false positives in 384 filters of random-label models.
- Sensitivity falls off quickly: at 5% frequency or at half strength, recovery is 13% or lower at q < 0.05; at 1% nothing is recovered (and the CNN did not learn the task, AUROC about 0.50). A motif used in a few percent of windows, or a weaker/degenerate one, would be mostly missed by this pipeline.
- The 0.4% of notebook 10 is lower than the filter-level share in the weakly planted models (2.8-3.5%) and far lower than in the strongly planted ones (25.6%), so the real models do not look like the strong-signal case. The sentence the data support: "the notebook-07 filters contain no motif signal as strong and frequent as the 20% / full-strength plant; signal at 5% or weaker is below this pipeline's detection range." Not supported: "the models contain no motifs".

## What the calibration does not show

- Planted motifs are independent, fixed-strength, uniformly positioned, one task (detect any plant). Real regulatory grammar (spacing, orientation, cooperative pairs, context-dependent affinity) is absent; real filters may encode motifs in ways a first-layer PFM cannot.
- Only a ShallowCNN (notebook-07 definition) on a T-cell background; the notebook-07 models were trained on a different task (cCRE vs matched negatives) and have different filter statistics. AttnCNN, other cell types, deeper architectures were not tested.
- Recovery depends on whether the CNN learned the plant; at 5%/1.0 and 20%/0.5 the AUROC is 0.56-0.63 and training hit the 25-epoch cap while still improving in the learnable conditions, so recovery there is a lower bound for longer training. Rates below 1% were not tried.
- "Family" at score >= 0.8 is a loose, unvalidated grouping (some families have 50-89 members); family recovery is more generous than exact recovery. Both are reported.
- 3 seeds x 10 motifs per condition: intervals were not computed; differences of a few motifs are not distinguishable.
- No established matcher (Tomtom or similar) was run, so we do not know whether our non-standard matcher is more or less sensitive than the field standard. The original W1.3 plan also asked for per-base attribution AUPRC; that was dropped to keep the experiment cheap.
- Validation windows are used both for early stopping and for the filter PFMs (as in notebook 10).

## Amendments after audit (2026-12-03)

- The GC-matching and family-size sentences above were corrected to the values in the committed CSVs (see the Design section).
- Motif database version: the notebook, dataset name (`irg-jaspar2024`) and input file (`jaspar2024_core_vert_nr.meme`) say JASPAR 2024, whereas `docs/data/DATA_CARD.md` says JASPAR 2026. This inconsistency is unresolved; no accession was spot-checked against a sources document for this track. Treat "JASPAR 2024" here as the name of the input file actually used.
- H1 sits close to the 50% bar (per-seed recovery 5, 7 and 8 of 10, no intervals); it should be read as "matcher detects strongly planted motifs at a moderate rate", not as a precise sensitivity estimate.
- Hugging Face: no artefact from this track was pushed to Hugging Face (none was deemed worth publishing); the HF push kernels run on 2026-12-03 belong to other tracks.
