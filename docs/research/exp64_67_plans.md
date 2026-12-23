# Experiments 64-67 (research-inspired wave): precommitted plans

Status: **research plans, nothing has been run.** Written 2026-12-24, after a literature scan
(web + github, 2026-12-24) that surfaced three directly relevant lines of work: the Mechanistic
Invariance Test for genomic language models (arXiv 2604.06549), a negative-set contamination
diagnosis paper (BIBM 2026 B290), and pretrained predictors (Sei; ChromBPNet) that have never
been evaluated under composition-matched controls. Sources were read at abstract/summary level;
the usual repo rule applies: verify against the full text before citing in the manuscript.

## 64. Mechanistic invariance tests on our own models (MIT-style)

**Question.** The MIT paper reports that genomic language models (including Caduceus) fail
positional regulatory logic: apparent sensitivity is driven by AT content correlation
(r = 0.78-0.96). Nobody has run this class of test on small trained-from-scratch models. Do the
models of this benchmark (ShallowCNN, CIM, tuned XGBoost) pass where gLMs fail?
**Design.** Implement the four probes on our trained models, applied to matched-background
windows: (a) AT titration (insert AT-rich vs GC-rich compensation tracts and measure score
sensitivity), (b) positional ablation (mask the motif-bearing segment at each position decile),
(c) spacing perturbation (move the strongest CIM motif sites apart/closer), (d) strand
orientation (reverse-complement only the motif instance). Score changes are compared against the
models' own composition-decodability to separate compositional from positional response.
**Rules.** R1: a model passes the MIT-style test if the positional/spacing/orientation probes move
its score by more than 3x the AT-titration sensitivity in >= 2 of 3 biosamples. Report per model.
**Compute.** Inference-heavy on saved models: ~2-3 t4-hours, < $2.

## 65. Negative-set contamination diagnosis (three routes)

**Question.** The benchmark's own run 13 found 5-10% of GC-matched negatives are cCREs of other
biosamples. The contamination-diagnosis literature proposes explicit routes (label overlap,
spectrum similarity, annotation leakage). Which routes apply here, and what does each cost?
**Design.** Quantify all three routes per biosample: (i) label overlap (known), (ii) 8-mer spectrum
similarity of negatives to positives (beyond the Jaccard-0.3 flag), (iii) annotation leakage
(negatives overlapping ENCODE candidate enhancers/promoters of *any* biosample, DNase peaks,
RepeatMasker artefacts). Re-estimate headline AUROCs after removing each route's contaminated
windows, for the tuned XGBoost, ShallowCNN and CIM fleets.
**Rules.** R1 (reported with intervals, no H rule): the AUROC delta per route, per model, per
biosample; and which route is the largest. Feeds the manuscript's threats section.
**Compute.** ~2 t4-hours, < $1.5.

## 66. Pretrained predictors under composition-matched control (Sei, ChromBPNet)

**Question.** Published pretrained predictors (Sei's global regulatory map; ChromBPNet
accessibility models) are used as evidence of sequence understanding, but - like AlphaGenome
before our exp 40 - have never been scored under GC+CpG-matched controls.
**Design.** Score our test windows with pretrained Sei (its chromatin-model 1,000-track
regulatory profile; pin the exact checkpoint from the Sei repo) and a pretrained ChromBPNet
accessibility model for K562/GM12878/T-cell where published models exist (pin from the
ChromBPNet model zoo; verify availability first - if a biosample lacks a published model, drop
that cell with a note, per plan discipline). Metrics: full and matched AUROC, invariance gap,
composition decodability of the scores; paired bootstrap vs tuned XGBoost as in exp 40.
**Rules.** R1: matched AUROC beats tuned XGBoost with a bootstrap-positive lower bound in >= 2 of
3 available biosamples = the pretrained predictor survives composition control. H0 otherwise.
R2: invariance gap <= 0.03 as elsewhere.
**Compute.** Sei is a modest conv net; ChromBPNet is per-base: ~4-6 t4-hours total, < $3.

## 67. Contextual-bias probe of Caduceus embeddings

**Question.** A NAR 2026 paper reports systematic contextual biases in a nucleotide transformer
(SegmentNT). Do the Caduceus embeddings we already rely on (runs 37/38, exp 43) carry the same
contextual bias on our windows?
**Design.** Using the cached `irg-lm-embeddings` (pretrained + random variants, 3 biosamples):
(a) ridge-decode the window's chromosomal position band (25 Mb bins) and gene density from the
embedding - context, not sequence signal; (b) compare pretrained vs random-init decodability;
(c) correlate residual positional decodability with the exp 43 stack gains.
**Rules.** R1: position-band decodability above R^2 0.2 with pretrained >> random (bootstrap
interval excluding 0) = contextual bias is present in our artefacts and must be added to the
manuscript's caveats. H0 = the cached embeddings are context-clean for our purposes.
**Compute.** Ridge regressions on cached arrays: < 1 t4-hour, < $0.5.
