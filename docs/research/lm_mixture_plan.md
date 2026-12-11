# Plan: composition-controlled evaluation and gated mixture of frozen DNA models for cCRE classification

Status: **planning document, not a result.** Nothing in section 4 has been run. Written 2026-12-11. Rules in section 5 are fixed before any stage 1 run; changes are made only as dated amendments.

## 1. How far to trust section 2

Prior-work notes were collected by four reading agents working from page text through summarising fetchers. PMC, bioRxiv and Nature pages were blocked in places, PDFs were not parsed, and parts of two papers (the tail of HetMoE, DART-Eval appendices) were not read. **Treat every entry as provisional until the paper's own tables have been read by a person.** "Not found" means not found in this reading, not that it does not exist.

## 2. Prior work and what it leaves open (provisional)

| Work | What it does | What it does not do |
|---|---|---|
| HetMoE, Mathematics 14(14):2489, 2026 | Gate over frozen CNN experts plus a fine-tuned DNABERT-6, for transcription-factor binding; GC- and repeat-matched negatives; entropy term against gate collapse | No composition term in the gate; no k-mer baseline; splits not stated as chromosome-held-out |
| SPACE, arXiv 2506.01833 (ICML 2025 per its abstract page) | Mixture-of-experts layers inside one trained model; gate loss concerns species | Experts are not external frozen models; no k-mer baseline; no GC/CpG/repeat control found |
| "What DNA Foundation Models Learn Beyond Sequence Composition", arXiv 2610.15711 (NeurIPS 2026 E&D per its abstract) | Frozen HyenaDNA, Caduceus, DNABERT-2, NTv3, Evo2 against 6-mer composition; tests concatenating 6-mers with embeddings | Generic benchmark sets, not cCRE; no chromosome-held-out splits; no tuned XGBoost; no stacking |
| DART-Eval, arXiv 2412.05430 | ENCODE cCRE tasks against shuffled or GC-matched backgrounds; finds no consistent LM advantage | No tuned k-mer baseline; no ensembling |
| Feng et al., Nature Communications 16:10780, 2025 | 57 classification datasets with frozen embeddings; mean pooling best | No composition control; no k-mer baseline; ensembling only as future work |

Not read: GROVER's GC statements (full text blocked). Do not cite them.

**Open, to our knowledge:** (i) frozen DNA models against tuned k-mer models on cCRE labels with GC, CpG and repeat matched, chromosome-held-out test sets; (ii) a gate trained to ignore composition, compared across ways of doing so.

## 3. Models

| Wave | Model | Licence seen | Note |
|---|---|---|---|
| 1 | HyenaDNA small-32k, rev 8fe770c7 | BSD-3-Clause | Passed notebook 35 smoke |
| 1 | Caduceus ph 131k, rev b0477522 | Apache-2.0 | Needs mamba-ssm 1.2.0.post1 and causal-conv1d 1.2.0.post2; runs on HF Jobs (run 35b), not on Kaggle |
| 1 | Mistral-DNA 138M hg38 | Apache-2.0 | Not yet smoke-tested; pin a revision first |
| 2 | DNABERT-2, DNABERT-S | Apache-2.0 per GitHub / card | Repo tags missing for DNABERT-2; confirm before use |
| out | Nucleotide Transformer | CC BY-NC-SA 4.0 / custom non-commercial | Excluded |
| out | Evo 2 1B | Apache-2.0 | Reported to need Hopper GPUs |
| out | Caduceus 1k repos, GENA-LM | no licence tag | GENA-LM is also T2T, not hg38 |

All models run repository code (trust_remote_code); pin exact revisions. HyenaDNA and Caduceus were pretrained on hg38 including chr19-22, which are our test chromosomes. Overlap for every model must be stated in any write-up; chromosome splits of each model are UNVERIFIED.

## 4. Stages

- **Stage 0 (done):** load and cost smoke, notebooks 35 and 35b.
- **Stage 1a (HF Jobs, GPU):** embed all 328,505 windows with each model (mean-pooled last hidden state), plus a random-initialised copy of each as control. Output to a private HF repo.
- **Stage 1b (small):** probes and baselines, rules in section 5.
- **Stage 2:** stacking and complementarity of experts (6-mer XGBoost, CNN, each LM), including the 6-mer-plus-embedding baseline.
- **Stage 3, only if stage 2 shows gain:** gated mixture with three composition controls compared against no control: (a) gate learns the residual of a composition-only model; (b) gradient-reversal penalty on GC/CpG bins; (c) training on data resampled to make label and GC independent. HetMoE's entropy term is an option against gate collapse. Report where the gate trusts each expert by GC and CpG bin.

## 5. Stage 1 precommitted design

Data: GC-matched tables from notebook 02 (PxALabs/irg-lm-windows); train chr1-14,X,Y, validation chr15-18, test chr19-22 touched once. Primary metric: test AUROC on the GC+CpG 8x8 matched set (matching code identical to notebooks 05-07), per biosample, with window-bootstrap 95% CI.

Same learner and budget for all feature sets: XGBoost, 32 random-search trials as in notebook 33, selected on validation. Feature sets: (a) 6-mer frequencies; (b) LM embedding; (c) 6-mer plus LM embedding; (d) GC and CpG o/e only (composition floor); (e) embedding of the random-initialised copy.

- **Gain G** = AUROC(c) minus AUROC(a), per model and biosample.
- **H1 for a model:** the lower 95% bound of G is above 0 in at least 2 of 3 biosamples, and the pretrained embedding beats its random-initialised control (b minus e, same rule).
- **H0 otherwise.** A model failing H1 is reported as adding nothing over 6-mers at matched composition.
- Reported, no rule: ridge decodability of GC and CpG o/e from each embedding (validation fit, test R2); embedding AUROC on the unmatched test set; seconds and cost per run.
- Stage 2 proceeds only if at least one model meets H1. If none does, that is the finding.

Cost estimate (unmeasured): about 0.4 GPU-h for HyenaDNA-small, about 2.6 GPU-h for Caduceus from the 35b test; at $0.40-1.00 per hour of t4/l4 hardware, roughly $10-20 for the wave 1 models including controls. Credits expire 2026-12-25.

## 6. Stage 1 outcome and stage 2 precommitted design (added 2026-12-11, after stage 1b, before any stage 2 run)

**Stage 1 outcome (record: `experiments/runs/20261211_irg-37b-lm-probes/`).** By the rule in section 5: HyenaDNA H1, Caduceus H1, Mistral-DNA H0. Gains of 6-mer+embedding over 6-mers on the matched test set were +0.008 to +0.012 (HyenaDNA) and +0.019 to +0.028 (Caduceus), with window-bootstrap lower bounds above 0 in all three biosamples; Mistral-DNA's were -0.006 to -0.004. GC and CpG o/e are almost fully decodable from HyenaDNA and Caduceus embeddings, also in the random-initialised copies. Stage 2 proceeds because at least one model met H1.

**Known weaknesses, handled in stage 2 and in the exploratory follow-up (run 37c, not part of any rule):** window-only bootstrap (follow-up adds a cluster bootstrap); no "6-mer + random embedding" control (follow-up adds it); pretraining overlap with test chromosomes. For HyenaDNA and Caduceus, `sequences_human.bed` (the interval file their code points to; whether it produced the released checkpoints is UNVERIFIED) labels train, valid and test intervals; chr19, 20 and 22 contain both train and held-out intervals, chr21 is train only. Mistral-DNA states no split. The follow-up reports the gain on matched test windows lying inside valid/test intervals as a sensitivity analysis.

**Stage 2 question.** Does a combination of experts that includes a language model beat the best combination of non-language-model experts, at matched composition?

**Experts (all frozen after training on train chromosomes):** E1 tuned 6-mer XGBoost (stage 1b search, selected on validation); E2 tuned convolutional network (notebook 33 `cnn_conv` search space, 32 trials, selected on validation); E3 HyenaDNA-embedding model; E4 Caduceus-embedding model (each E3, E4 an XGBoost on the embedding alone, 32 trials, as feature set b). Mistral-DNA is excluded (H0).

**Combiners (trained on validation chromosomes only, using expert outputs on validation windows; test chromosomes untouched until all choices are fixed):**
- C0: best single non-LM expert (E1 or E2, chosen on validation).
- C1: non-LM stack: logistic regression on logits of E1, E2.
- C2: LM stack: logistic regression on logits of E1, E2, E3, E4.
- C3: simple average of rank-normalised outputs of E1-E4 (no trained combiner).
- C4: stage 1's best 6-mer+embedding concatenation model (feature set c; Caduceus unless validation says otherwise).
Combiners see expert outputs only, no composition features.

**Primary comparison:** matched-test AUROC of C2 minus C1, per biosample, with paired cluster-bootstrap 95% intervals (clusters from `PxALabs/irg-cluster-assignments`, tau 0.2, B=2000).
- **H1 (stage 2):** the lower bound of C2 minus C1 is above 0 in at least 2 of 3 biosamples.
- **H0 otherwise:** language-model experts add nothing to the non-LM stack at matched composition.
- Secondary, no rule: C2 minus C4; C3 against C1; the same comparison restricted to windows inside pretraining valid/test intervals (HyenaDNA and Caduceus experts only; Mistral-DNA excluded); and which expert each stack weights, split by GC and CpG bin.
- Stage 3 (composition-controlled gate) starts only if stage 2 is H1 and the C2 minus C1 gain is not confined to the pretraining-overlap windows; otherwise the finding is reported as it stands.

**Cost note (estimate).** Expert E2 training is the new GPU cost; E1, E3, E4 reuse the stage 1b recipe. Roughly 1-2 GPU-hours per biosample at $0.40-$0.60/h. Credits expire 2026-12-25.

## 7. Stage 2 outcome (added 2026-12-11; record `experiments/runs/20261211_irg-38-lm-stage2/`)

Verdict by the section 6 rule: **H0**. C2 (stack with HyenaDNA and Caduceus experts) minus C1 (stack of 6-mer and CNN experts), matched-test AUROC with cluster-bootstrap 95% intervals: T cell +0.0024 [+0.0008, +0.0042]; K562 +0.0007 [-0.0014, +0.0026]; GM12878 +0.0011 [-0.0002, +0.0024]. The lower bound is above 0 in one of three biosamples, so the rule is not met and **stage 3 (composition-controlled gate) is not started.** On windows outside the HyenaDNA/Caduceus pretraining train intervals the differences are +0.0024, +0.0001, +0.0006, all with intervals including 0.

Reading, with the caveats in sections 5 and 6: frozen language-model embeddings carry a real but small signal over 6-mers (Caduceus: +0.019 to +0.028, robust to the cluster bootstrap, a random-embedding control and the pretraining-held-out subset; HyenaDNA: mostly reproduced by a random embedding; Mistral-DNA: none), and most of it is redundant with a tuned CNN. Trained stacking beats a plain average and a single 6-mer + embedding model. The finding is reported as it stands: it is a negative result for the gated-mixture hypothesis, and a modest positive result for Caduceus over 6-mers.
