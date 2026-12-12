# 3.12 Frozen DNA language-model embeddings and expert stacking (draft, language-model extension)

> Draft status: see `README.md`. Every number below is copied from the run records named in brackets (`experiments/runs/20261211_irg-37a-lm-embed`, `-37b-lm-probes`, `-37c-lm-followup`, `-38-lm-stage2`) and the plan `docs/research/lm_mixture_plan.md`. Stage 1 and stage 2 rules were written before the runs; 37c is exploratory and is labelled so wherever it is used.
> [TODO for authors: (b) renumber if sections 3.1-3.11 change; (c) the prior-work statements in 3.12.6 were checked through a summarising fetch tool on 2026-12-12 and still need a human read of the papers; (d) repository names, DOIs and licences for the embeddings repository are provisional and private.]

**RQ10.** Do frozen embeddings of pretrained DNA language models add information about cCRE status beyond tuned 6-mer features once GC and CpG composition is matched?
**RQ11.** Does a stack of experts that includes language-model experts beat the best stack without them under the same conditions?

## 3.12.1 Design

Models (frozen, pinned revisions, mean-pooled last hidden state, float16): HyenaDNA small-32k (BSD-3-Clause, 256 dim), Caduceus-ph 131k (Apache-2.0, 256 dim), Mistral-DNA 138M hg38 (Apache-2.0, 768 dim). Each has a random-initialised control with the same architecture and seed-0 weights. All 328,505 GC-matched windows were embedded (T cell 85,180; K562 114,480; GM12878 128,845) [37a]. Nucleotide Transformer (non-commercial licence), DNABERT-2 (repository licence unverified) and Evo 2 1B (reported to need Hopper GPUs) were not used.

Stage 1 (precommitted): one learner (XGBoost, 32 random-search trials, notebook 33 space, selection on validation chromosomes) on 6-mer frequencies (a), embedding (b), 6-mer plus embedding (c), GC+CpG only (d) and the random-initialised embedding (e). Primary metric: test AUROC on the GC+CpG 8x8 matched set. Gain G = AUROC(c) - AUROC(a). A model passes (H1) if the lower 95% window-bootstrap bound of G is above 0 and that of AUROC(b) - AUROC(e) is above 0, each in at least 2 of 3 biosamples [37b].

Stage 2 (precommitted): experts E1 6-mer XGBoost, E2 CNN (notebook 33 cnn_conv search, 32 trials), E3 HyenaDNA-embedding XGBoost, E4 Caduceus-embedding XGBoost; logistic-regression stackers fitted on validation-chromosome logits; C1 = E1+E2, C2 = E1+E2+E3+E4. H1 if the lower bound of the cluster-bootstrap interval of AUROC(C2) - AUROC(C1) is above 0 in at least 2 of 3 biosamples [38]. Mistral-DNA was excluded from stage 2 because it failed stage 1.

Exploratory follow-up (not precommitted) [37c]: paired cluster bootstrap (8-mer Jaccard clusters at tau 0.2), a "6-mer plus random embedding" control, and a sensitivity subset of matched test windows lying inside intervals labelled validation or test in `sequences_human.bed`, the interval file that the HyenaDNA and Caduceus code points to (whether it produced the released checkpoints is unverified).

## 3.12.2 Stage 1: a small gain over 6-mers for HyenaDNA and Caduceus [37b]

Baselines on the matched test set: 6-mers 0.741 (T cell), 0.769 (K562), 0.755 (GM12878); GC and CpG alone 0.535, 0.538, 0.535.

| Model | G, T cell | G, K562 | G, GM12878 | Verdict |
|---|---|---|---|---|
| HyenaDNA | +0.011 [+0.007, +0.017] | +0.008 [+0.004, +0.012] | +0.011 [+0.007, +0.015] | H1 |
| Caduceus | +0.028 [+0.022, +0.033] | +0.019 [+0.015, +0.024] | +0.020 [+0.015, +0.025] | H1 |
| Mistral-DNA | -0.004 [-0.007, +0.000] | -0.006 [-0.009, -0.003] | -0.005 [-0.008, -0.001] | H0 |

(Window-bootstrap 95% intervals.) The pretrained-minus-random embedding difference (b - e) was +0.077/+0.091/+0.090 (HyenaDNA), +0.075/+0.078/+0.066 (Caduceus) and +0.038/+0.031/+0.049 (Mistral-DNA), lower bounds above 0 everywhere.
GC and CpG o/e were almost fully decodable from the HyenaDNA and Caduceus embeddings by ridge regression (test R2 0.99 to 1.00 for GC, 0.94 to 0.98 for CpG), also in the random-initialised copies; for pretrained Mistral-DNA R2 was 0.81 to 0.85 (GC) and 0.69 to 0.70 (CpG), and 0.38 to 0.42 (GC) in its random copy.

## 3.12.3 Exploratory follow-up: only Caduceus's gain is robust [37c]

| | Gain over 6-mers, cluster bootstrap | Pretrained minus random embedding, each with 6-mers | Gain, windows outside the pretraining train intervals only |
|---|---|---|---|
| HyenaDNA (T cell / K562 / GM12878) | +0.012 [+0.005, +0.020] / +0.008 [+0.004, +0.013] / +0.011 [+0.006, +0.016] | +0.002 [-0.003, +0.008] / +0.004 [-0.001, +0.008] / +0.008 [+0.003, +0.013] | +0.011 [+0.002, +0.020] / +0.008 [+0.001, +0.015] / +0.010 [+0.003, +0.017] |
| Caduceus | +0.028 [+0.021, +0.035] / +0.019 [+0.014, +0.024] / +0.020 [+0.015, +0.026] | +0.021 [+0.015, +0.028] / +0.017 [+0.012, +0.022] / +0.018 [+0.013, +0.023] | +0.028 [+0.018, +0.040] / +0.021 [+0.013, +0.028] / +0.018 [+0.011, +0.027] |
| Mistral-DNA | -0.004 [-0.009, +0.002] / -0.006 [-0.010, -0.003] / -0.005 [-0.009, -0.001] | +0.007 [+0.003, +0.011] / +0.003 [+0.000, +0.006] / +0.006 [+0.002, +0.009] | -0.001 [-0.007, +0.006] / -0.005 [-0.011, -0.001] / -0.008 [-0.014, -0.002] |

The Caduceus gain survives the cluster bootstrap, clearly exceeds a random embedding added to the same 6-mers, and is unchanged on windows that, by the interval file, were not training sequence for the pretraining. HyenaDNA's gain over 6-mers is largely reproduced by a random embedding (intervals for the pretrained-minus-random difference include 0 in T cell and K562): for that model the gain does not show that pretraining helped. Mistral-DNA adds nothing.

## 3.12.4 Stage 2: language-model experts add at most 0.002 AUROC to a 6-mer plus CNN stack [38]

| Matched-test AUROC | T cell | K562 | GM12878 |
|---|---|---|---|
| E1, 6-mer XGBoost | 0.741 | 0.769 | 0.755 |
| E2, CNN | 0.770 | 0.786 | 0.784 |
| C1, stack E1+E2 | 0.776 | 0.791 | 0.793 |
| C2, stack E1-E4 | 0.778 | 0.792 | 0.794 |
| C2 - C1, cluster bootstrap | +0.0024 [+0.0008, +0.0042] | +0.0007 [-0.0014, +0.0026] | +0.0011 [-0.0002, +0.0024] |

The lower bound is above 0 in one of three biosamples, so the precommitted rule gives **H0**; the composition-controlled gate (planned stage 3) was therefore not built. On windows outside the pretraining train intervals, C2 - C1 was +0.0024 [-0.0001, +0.0052], +0.0001 [-0.0029, +0.0028] and +0.0006 [-0.0013, +0.0026]. Secondary results (no rule): C2 beat the single 6-mer-plus-embedding model C4 by +0.010 [+0.003, +0.018], +0.003 [-0.002, +0.008] and +0.019 [+0.013, +0.024]; an unweighted average of the four experts was worse than C1 in all three biosamples (-0.030, -0.015, -0.023).

## 3.12.5 What the evidence supports

- Frozen embeddings of HyenaDNA and Caduceus carry a small amount of information about cCRE status beyond tuned 6-mers at matched GC and CpG (+0.008 to +0.028 AUROC); only Caduceus's is distinguishable from what a random embedding provides.
- Most of that information is already available to a tuned CNN: adding language-model experts to a 6-mer plus CNN stack changes matched AUROC by at most 0.002, and the rule for a useful addition is met in one of three biosamples.
- The evidence does not support the hypothesis that a gated mixture over language-model experts improves over simpler baselines here. It does not test a gate trained to ignore composition, because stage 2 failed first.

## 3.12.6 Relation to prior work (re-read before submission)

Checked on 2026-12-12 against the HTML full texts (arXiv HTML pages and the MDPI page) through a summarising fetch tool, so quotes and negative findings ("not seen") are still not verified by a human reading; the arXiv PDFs could not be read.

- **HetMoE** (Tripathi et al., Mathematics 14(14):2489, 2026): a dense soft mixture over frozen transcription-factor-binding experts whose gate sees only 32-dimensional expert embeddings. The selected pool is 21 CNN experts; fine-tuned DNABERT-6 experts are an optional extension (a 28-expert pool did not improve the mean). Its baselines are DeepSEA, DanQ, fine-tuned DNABERT-6, a static average and the best single expert; we did not see a k-mer baseline or any composition-invariance claim or test. Its negatives are described as GC- and repeat-matched in the main text and as dinucleotide-shuffled in an appendix, an inconsistency in that paper.
- **SPACE** (ICML 2025, arXiv 2506.01833): mixture-of-experts layers replace feed-forward layers inside one model that is pretrained and then fine-tuned; it does not combine separately pretrained frozen models.
- **Civale, Bagdanov and Magi, "What DNA Foundation Models Learn Beyond Sequence Composition"** (arXiv 2610.15711): frozen representations from five DNA foundation models against normalised k-mer frequencies on 57 classification datasets and 2 regression tasks, with random forest, L2 logistic regression and MLP heads, and a 6-mer plus embedding concatenation. It states that it builds no new chromosome- or locus-disjoint splits. It is the closest prior work to RQ10; it uses no SCREEN cCRE labels, no GC matching, no tuned CNN and no stacking test.
- **DART-Eval** (arXiv 2412.05430): uses ENCODE cCREs as positives, but its cCRE tasks use dinucleotide-shuffled sequences as negatives; GC-matched backgrounds appear only in a DNase-seq peak task. Its controls are dinucleotide-preserving, not GC-matched, so we must not describe it as using GC-matched cCRE negatives.

To our knowledge, a composition-matched, chromosome-held-out comparison of frozen embeddings with tuned k-mer and CNN baselines on SCREEN cCRE labels, with a precommitted stacking test, was not found; this is stated as "not found in a limited search", and nothing in the four papers contradicts it.

## 3.12.7 Threats to validity specific to this section

1. **Pretraining overlap.** HyenaDNA and Caduceus were pretrained on hg38, and by the interval file chr19, 20 and 22 contain both training and held-out intervals while chr21 is training only; Mistral-DNA states no split. The outside-training-intervals analysis is a sensitivity check that depends on that file being the one used for the released checkpoints (unverified) and covers 2,472 of 6,514 (38%), 4,088 of 9,940 (41%) and 4,373 of 11,274 (39%) matched test windows in T cell, K562 and GM12878.
2. **One run per setting.** One embedding extraction and one 32-trial search per feature set; training-seed variance is not in any interval. GPU XGBoost reproduced the stage 1 point estimates in 37c, which suggests low search noise but is not a seed study.
3. **Window and cluster bootstraps** capture sampling of test windows and related-sequence clusters, not retraining variance.
4. **Caduceus precision.** 180 of 256 pretrained Caduceus dimensions are nearly constant (standard deviation below 0.001, checked on T cell) and float16 storage is coarser than their variation; any signal there is lost.
5. **Stacker inputs.** Base experts were selected on validation chromosomes and the stackers were fitted on the same chromosomes; the test chromosomes were not used for any choice.
6. **Composition in embeddings.** GC and CpG can be read almost perfectly from HyenaDNA and Caduceus embeddings even untrained, so an unmatched evaluation of those embeddings would be confounded by composition.
7. **Scope.** Three small and mid-size models were tested; larger or differently trained models may behave differently, and Nucleotide Transformer and DNABERT-2 were not included.
