# CIM: a composition-invariant motif-syntax model — precommitted plan (experiment 39)

Status: **research plan, nothing has been run.** Written 2026-12-13, following the style of
`docs/research/lm_mixture_plan.md`. Every rule below is fixed before the first run; a negative
result is reported as a result.

## 1. Motivation, from this repository's own findings

- Composition shortcuts dominate the cCRE task: after GC+CpG+repeat matching every model falls to
  0.69-0.76 AUROC (`docs/results/phase1_unified_baselines.md`, `repeat_control.md`). No model in
  the benchmark is *invariant to composition by construction*; all rely on the test set for the
  control.
- The one real CNN edge (GM12878) lives in local motif arrangement at ~7-100 bp (`shuffle_ladder.md`),
  a regime k-mer features cannot encode (`planted_grammar.md`).
- Post-hoc interpretation recovers almost nothing (0.4% of filters match JASPAR at FDR; `motif_fdr.md`),
  so interpretability should be structural, not recovered.

CIM (Composition-Invariant Motif-syntax model) addresses all three: motif scanning whose scores are
standardised against each sequence's own composition, a low-rank pairwise syntax head targeting the
7-100 bp regime, and a logit that is an exact sum of named motif and pair contributions.

## 2. Architecture (fixed before the run)

- Input: one-hot (B, 4, 1000), reverse-complement augmentation at training time, strand-symmetric
  scoring at inference (per-position max over the two strands).
- **Motif layer:** M = 128 filters, width k = 19. The first M_s = 64 are seeded from JASPAR 2024 CORE
  vertebrates (log-odds of the PFM against a uniform background; motif selection from training
  chromosomes only, by best mean seed score on a training subsample). The remaining 64 are free
  (random init, scaled by the seed-score standard deviation).
- **Composition standardisation (the invariance mechanism):** for each motif m and sequence, let
  s_1..s_L be the strand-symmetric scores at all L positions of that sequence. The feature is
  z_m = (max_l s_l - mean_l s_l) / (std_l s_l + eps). A GC-rich sequence inflates all motif scores;
  dividing by the sequence's own score distribution removes that level shift by construction, with
  no reference to the class label or the test set.
- **Head:** logit = b + sum_m w_m z_m + sum_{r=1..R} (sum_m a_rm z_m)(sum_m b'_rm z_m), rank R = 8.
  The linear part is an exact per-motif decomposition; each rank-r term is a named pair-basis
  contribution, so the full logit is an exact sum of M + R + 1 named terms. No hidden layers.
- Training: AdamW (lr 3e-3, weight decay 1e-4), batch 256, BCE **plus a seed-anchor penalty
  (1.0 x mean squared difference between seeded filters and their JASPAR seeds; smoke sweeps showed
  the seeded filters drift to anti-correlation without it, and weight 1.0 clears the 0.7 correlation
  bar with no accuracy cost, voiding R3 otherwise)**, early stopping on
  validation AUROC (patience 5), at most 30 epochs, seeds 0/1/2 (mean reported).

## 3. Precommitted decision rules

Primary metric: test AUROC on the GC+CpG 8x8 matched set, mean over seeds 0/1/2, per biosample
(tcell, k562, gm12878). Comparison baseline: tuned XGBoost 6-mer numbers in `docs/results/xgb_wide.md`.
Intervals: paired window bootstrap on seed-0 predictions, B = 2000, seed 0 (the repo's standard).

- **R1 (main): H1** if the lower 95% bound of CIM minus tuned XGBoost (matched AUROC) is above 0 in
  at least 2 of 3 biosamples. H0 otherwise; H0 is a finding ("a structurally composition-invariant
  model does not beat a tuned k-mer baseline at matched composition").
- **R2 (invariance): pass** if CIM's AUROC on the full (unmatched) test set exceeds its matched-set
  AUROC by at most 0.03 in all biosamples (a composition-reading model, like the CNNs, shows a much
  larger gap). Fail = the standardisation does not deliver invariance in practice.
- **R3 (interpretability): pass** if seeded filters keep a median Pearson correlation of at least 0.7
  with their JASPAR seeds after training, and the top contributing motifs of the GM12878 model are
  enriched for B-lymphoid factors (SPI1/IRF family) over K562.
- **R4 (ablations, seed 0 only):** (a) no-standardisation variant (raw max scores), (b) no-pairwise
  variant (linear head only). Reported as attribution of the two mechanisms; no pass/fail rule.

## 4. Compute and artefacts

- Platform: Hugging Face Jobs, t4-small (same image as run 37). Estimated under 3 GPU-hours total
  (3 biosamples x 3 seeds + 2 ablations x 3 biosamples at seed 0); the motif layer is cheap.
- Inputs: the GC-matched tables from `PxALabs/encode-regulatory-elements` (verified against
  MANIFEST.sha256 inside the job).
- **Outputs: every trained model (state dict + JASPAR seed mapping, safetensors, no pickle) and every
  result table goes to a NEW Hugging Face repo under PxALabs, created before the first run and named
  by the maintainer.** Run records land in `experiments/runs/20261213_irg-39-cim/` per CONTRIBUTING.md.
- Smoke run first (256 rows per biosample) on the same image before any full run, as in run 37.

## 5. What this experiment cannot show

- A positive R1 does not show regulatory grammar is *understood*; the pairwise terms may still fit
  residual composition. The shuffle-ladder test (6-let and block shuffles on the trained model) is a
  follow-up, not part of this run.
- cCRE labels are consortium annotations with known circularity (`cpg_bio_followup.md`); all
  conclusions inherit that caveat.
- One architecture, one width, one rank; no search. If H0, the negative is about *this* design.
