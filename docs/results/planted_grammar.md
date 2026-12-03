# Where does motif-pair grammar beat composition? A planted-grammar benchmark on real backgrounds (notebook 22, experiment W2.3)

Run `20261203_irg-22-planted-grammar` (Kaggle v2, T4 GPU, 2,694 s kernel time). Hypotheses, design and the decision rule were fixed in the notebook header before any run; the only change after the smoke run (v1) was adding an "order" arm, described below. Everything here is a statement about **learnability of a synthetic rule**, not about real regulatory DNA.

## Design in brief
- Backgrounds: GM12878 GC-matched negative windows (notebook-02 tables), 500 bp centre crop, windows containing either motif or its reverse complement removed; train / val / test backgrounds come from the matching chromosome split. Implemented in-house (the inMOTIFin package was not verified and is not used).
- Two fixed synthetic 8-mers (ACTAGTCA, GGTATCCT), not real TF motifs. Positive: A then B, same strand, gap g. Each negative is built on the **same background** as its positive.
- Arms: **spacing** (same motifs and strand, gap drawn from 0-120 with |gap - g| >= 2; identical insert content), **order** (B then A at gap g; identical insert content; added after the smoke run), **orientation** (B replaced by its reverse complement; insert content differs), **presence** (negative has no motifs; control).
- Models, fixed hyper-parameters, no search: ShallowCNN, AttnCNN (notebook-07 architectures), a new DilatedCNN (7 residual blocks, dilations 1-64, receptive field about 260 bp), XGBoost on 6-mer frequencies, XGBoost on the three notebook-15 spaced masks (span at most 9 bp), XGBoost on 1-3-mer composition only. 2 seeds, ensemble AUROC on 2,000 test pairs, no reverse-complement averaging. Training sets of 3,000 and 500 pairs.

## Precommitted rule applied
Cells beyond 6 bp: spacing arm, g in {8, 12, 16, 24, 32, 64, 100}, 3,000 training pairs. Gap = best CNN minus best XGBoost (each chosen by validation AUROC), 95% pair bootstrap (300 replicates, test-sampling noise only).

| g | best CNN | best XGBoost | gap | 95% CI |
|--:|--:|--:|--:|:--|
| 8 | 1.000 | 0.497 | +0.503 | [0.488, 0.517] |
| 12 | 1.000 | 0.503 | +0.497 | [0.483, 0.510] |
| 16 | 1.000 | 0.490 | +0.510 | [0.496, 0.523] |
| 24 | 1.000 | 0.519 | +0.481 | [0.468, 0.494] |
| 32 | 1.000 | 0.499 | +0.501 | [0.487, 0.516] |
| 64 | 1.000 | 0.506 | +0.494 | [0.480, 0.507] |
| 100 | 1.000 | 0.501 | +0.499 | [0.485, 0.512] |

**H1 (the CNN wins) holds: 7 of 7 cells have gap >= 0.05 with CI lower bound above 0.** The decision is not a surprise and should not be oversold: the XGBoost features cannot represent the signal at these spacings by construction (k-mer and spaced-k-mer frequencies carry no distance information beyond their span of 6-9 bp), so XGBoost sits at chance, as does composition-only XGBoost. The claim "k-mers suffice" is therefore not supported for these features, and **nothing here says anything about k-mer models with long-range pair features**, which were not tested.

## Validity gates
- (a) composition-only XGBoost within 0.5 +- 0.03 in every spacing cell: **fails in the g = 0 cell** (0.581 at 3,000 pairs, 0.560 at 500), and holds in the other ten spacing cells (0.494 to 0.512). At g = 0 the A-B junction creates 2-3-mer content that the spaced negatives lack, so composition is genuinely not identical there; per the rule, no gap from the g = 0 cell is interpreted. The primary cells (g > 6) all pass.
- (b) presence arm: best CNN and best XGBoost both 1.000, passes.

## The map: where does grammar beat composition (test AUROC, 3,000 training pairs, spacing arm)
| g | ShallowCNN | AttnCNN | DilatedCNN | XGB 6-mer | XGB spaced | XGB composition |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | 1.000 | 1.000 | 1.000 | 0.998 | 1.000 | 0.581 (gate fails) |
| 2 | 1.000 | 1.000 | 1.000 | 0.993 | 1.000 | 0.494 |
| 4 | 1.000 | 1.000 | 1.000 | 0.519 | 0.997 | 0.498 |
| 6 | 1.000 | 1.000 | 1.000 | 0.497 | 0.707 | 0.499 |
| 8 | 0.999 | 1.000 | 1.000 | 0.509 | 0.497 | 0.509 |
| 12 | 0.509 | 1.000 | 1.000 | 0.503 | 0.507 | 0.512 |
| 16 | 0.516 | 1.000 | 1.000 | 0.490 | 0.497 | 0.506 |
| 24 | 0.493 | 1.000 | 1.000 | 0.488 | 0.519 | 0.502 |
| 32 | 0.499 | 0.798 | 1.000 | 0.500 | 0.499 | 0.500 |
| 64 | 0.508 | 0.812 | 1.000 | 0.488 | 0.506 | 0.501 |
| 100 | 0.500 | 0.498 | 1.000 | 0.501 | 0.512 | 0.501 |

Regime map, in words:
- **g <= 2:** everything works, including 6-mer XGBoost (the pair fits inside a 6-mer window or the junction k-mers are visible); this is composition, not grammar.
- **g = 4 to 6:** only the spaced-mask XGBoost keeps up (0.997 at g = 4, 0.707 at g = 6; with 500 training pairs 0.937 at g = 4 and 0.519 at g = 6). Spaced k-mers extend the k-mer regime by about 4 bp and no further.
- **g >= 8:** XGBoost variants are at chance. The ShallowCNN (one conv layer, receptive field 15, global max pool) stops at g = 8 (0.999) and is at chance from g = 12. The AttnCNN reaches g = 24 at 3,000 pairs, only partly g = 32-64 (0.80-0.81) and fails at g = 100; at 500 pairs it fails from g = 24. **The DilatedCNN reaches 1.000 at every spacing, at both training sizes.**
- 500 training pairs (spacing arm) give the same ordering with the thresholds shifted one step shorter (AttnCNN 0.997 at g = 16, 0.501 at g = 24).
- **Order arm** (identical insert content, B before A; 3,000 pairs): DilatedCNN 1.000 at g = 0, 6, 12, 32, 100; AttnCNN 1.000 to g = 12, 0.835 at 32, 0.594 at 100; ShallowCNN 1.000 to g = 6 only; XGBoost 6-mer / spaced chance beyond g = 6 (spaced 0.762 at g = 6). Composition-only is at chance for g >= 6.
- **Orientation arm: every model including composition-only XGBoost gets about 1.000 or 0.91 at all spacings.** It is solved by k-mer presence (reverse-complement B has different k-mers), so it does not test grammar; this was seen in the smoke run and motivated the order arm. Do not cite it as grammar evidence.

## Caveats
- **Saturation and an easy task.** The DilatedCNN reaches 1.000 everywhere and the rule is deterministic and noise-free; the benchmark says which architectures *can represent and learn* a clean rule at a given spacing, not how they cope with degenerate motifs, mutations, multiple instances or noisy rules.
- **The XGBoost result is by construction** for the features used. A fair "k-mers suffice" test would need long-range pair features (for example k-mer pairs at distance d); not done.
- **AttnCNN may be under-trained at long spacings:** 7 of its 3,000-pair runs ended at the 40-epoch cap. At g = 32 and 64 its two seeds reached 0.72 / 0.81 and 0.74 / 0.81 test AUROC; the seed-0 run at g = 32 stopped at 39 epochs, not at the cap. The committed CSVs hold only final val/test AUROC and epoch counts, not learning curves, so "still improving at the cap" is not verifiable from them. Its failure region may therefore be partly an optimisation limit rather than an architecture limit. Not tested with longer training.
- Fixed, untuned hyper-parameters for all families; 2 seeds; the bootstrap covers test sampling only, not seed or training-set variance; backgrounds are shared across cells (fresh positions/gaps per cell).
- One motif pair, one background source (GM12878 negatives), 500 bp windows; the g = 0 gate failure above.
- AUROC of 1.000 is rounded; the CI of exactly zero width in several matched cells reflects saturation, not exactness.

## Reproducibility
Notebook `kaggle/kernels/22-planted-grammar/22_planted_grammar.ipynb` (kernel version 2); tables and logs in `experiments/runs/20261203_irg-22-planted-grammar/`. Models (CNN state dicts and XGBoost `.ubj` for the 3,000-pair cells) are kept as Kaggle kernel output; upload to one private Hugging Face repo `PxALabs/irg-planted-grammar` is done by notebook 22b (kernel `irg-22b-push-planted-grammar-to-hf`). Its first automatic run on push failed because the `HF_TOKEN` secret was not attached and uploaded nothing. The user then ran it on Kaggle on 2026-12-03; it completed and the files landed and were listed on HF.

**Amendment note (2026-12-03, added after the audit; the precommitted text is unchanged).** (1) The notebook header, written before any run, says the XGBoost spaced masks "cannot span gaps above ~1 bp"; the masks span at most 9 bp (as stated in the methods above) and spaced XGBoost does work at g = 4 (0.997, 3,000 pairs). The header wording is loose; the results above are the evidence. (2) The header lists the spacing, orientation and presence arms; the order arm was added after smoke run v1 and before full run v2. The H1/H0 decision rule was not changed. (3) Notebook 22b's automatic run on push was an unintended side effect of pushing a kernel that reads a secret; it failed without the secret and uploaded nothing.
