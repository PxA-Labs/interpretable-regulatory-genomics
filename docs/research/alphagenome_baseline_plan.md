# AlphaGenome under shortcut-controlled evaluation — precommitted plan (experiment 40)

Status: **research plan, nothing has been run.** Written 2026-12-13, in the style of
`docs/research/lm_mixture_plan.md`. Decision rules below are fixed before the first run.

## 1. Question and why it is ours to ask

Does the current state-of-the-art sequence-to-function model (AlphaGenome, Google DeepMind; free
research API, non-commercial, rate-limited) separate active cCREs from GC-matched background better
than a tuned 6-mer XGBoost, once composition shortcuts are controlled? To our knowledge no
shortcut-controlled evaluation of AlphaGenome exists; the repo's benchmark is exactly the instrument
for it (`docs/results/phase1_unified_baselines.md`, `xgb_wide.md`). The repo's own language-model
section 3.12 found frozen HyenaDNA/Caduceus embeddings add little at matched composition; whether a
model trained directly on regulatory tracks does better is the open question this experiment answers.

## 2. Design

- **Data:** the existing GC-matched test sets (test chromosomes chr19-22) of tcell, k562, gm12878 —
  the same windows scored by every previous method, plus their GC+CpG 8x8 matched subsets and the
  repeat-matched subsets. No training is done; this is inference-only.
- **Score per window:** AlphaGenome API, sequence input centred on the 1,000 bp window with
  context as the API default. Primary score: mean predicted DNase/accessibility over the window.
  Secondary scores (reported, no rule): mean predicted H3K27ac and H3K4me3, and the aggregate
  RNA expression prediction. One API call per window; total about 3 x (test set size) calls,
  subject to rate limits, run over days if necessary.
- **Comparison baselines (already computed or recomputed identically):** tuned 6-mer XGBoost,
  ShallowCNN, and CIM (experiment 39). Paired window bootstrap (B = 2000, seed 0) on the matched
  subsets for each pairwise difference.
- **Caveat recorded up front:** AlphaGenome was pretrained on ENCODE data including the test
  chromosomes, and on the very marks that define cCRE labels. Its scores may be partly circular
  with the labels. This is the same caveat the repo already documents for HyenaDNA/Caduceus
  (run 37 pretraining-overlap note) and for the labels themselves (`cpg_bio_followup.md`).

## 3. Precommitted decision rules

Primary metric: matched (GC+CpG 8x8) test AUROC per biosample.

- **R1 (main): H1** if the lower 95% bound of AlphaGenome minus tuned XGBoost (matched AUROC) is
  above 0 in at least 2 of 3 biosamples. H0 otherwise: "the state-of-the-art model does not beat a
  tuned k-mer baseline at matched composition" — a finding, reported as such.
- **R2 (shortcut reliance): pass** if AlphaGenome's full-minus-matched AUROC gap is at most 0.03
  in all biosamples (same bar as CIM, experiment 39). Fail = AlphaGenome also leans on composition.
- **R3 (circularity control): reported, no rule.** Re-score excluding windows overlapping
  AlphaGenome's likely pretraining intervals if the API exposes them; otherwise state the caveat
  and compare with the HyenaDNA/Caduceus overlap analysis (run 37).
- **R4 (probe, no rule):** AUROC of a composition-only model (GC, CpG o/e, repeat) on AlphaGenome's
  own scores, as a decodability check of how much composition its scores carry.

## 4. Compute, artefacts and blockers

- Compute: API calls only (inference). Expected cost near zero in GPU credits; run from a small
  CPU job or locally with checkpointing per 500 windows.
- Outputs: per-window AlphaGenome scores -> `PxALabs/irg-alphagenome-scores` (new private dataset);
  results and verdict -> `PxALabs/irg-cim-runs` (or a sibling run-results repo, maintainer's choice).
- Run record: `experiments/runs/20261213_irg-40-alphagenome/` per CONTRIBUTING.md.
- **Blocker: an AlphaGenome API key.** The key must be requested from DeepMind by a human;
  nothing can run until it is in hand. Rate limits must be measured on the first 100 windows and
  the schedule planned around them before the full pull.

## 5. What this experiment cannot show

- It evaluates AlphaGenome's scores, not its training; we cannot ablate its pretraining.
- A single-track API score is a lower bound on what the model can do with a tuned readout;
  H0 here means "not for free", not "never".
- Non-commercial API terms; this experiment's outputs must respect them in any data release.
