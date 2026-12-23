# Experiments 46-48 (tier 1): precommitted plans

Status: **research plans, nothing has been run.** Written 2026-12-23. Each experiment's decision
rules are fixed before its first run. Tracker: `docs/research/experiment_programme_tracker.md`.

## 46. CIM-2: shuffle-based composition standardisation (round 2)

**Question.** Exp 39 showed the z-max standardisation does not deliver invariance (R2 FAIL,
gaps 0.09-0.16). Does standardising each motif score against K dinucleotide-preserving shuffles
of the *same sequence* (a real composition null) deliver it?

**Design.** CIM-2 = CIM (exp 39) with features `z_m = (max s_m - mean_k max s_m^{shuffle_k}) / (std_k max s_m^{shuffle_k} + eps)`, K = 8 shuffles per sequence generated on GPU (random edge-join dinucleotide shuffle; the shuffle preserves the sequence's dinucleotide distribution exactly). Same seeds/arms/eval as exp 39; same tuned-XGBoost baseline; + ablation K = 4.

**Rules.** R1 (beats tuned XGBoost at matched composition): lower bound of paired bootstrap > 0 in >= 2 of 3 biosamples, else H0. R2 (the round-2 question): full-minus-matched gap <= 0.03 in all biosamples, and strictly smaller than CIM's gap by >= 0.05 with interval excluding 0. R3 as exp 39 (seed Pearson >= 0.7; GM12878 SPI1 enrichment). **If R2 fails again with a real shuffle null, that is the finding: motif-level composition invariance is not achievable by score standardisation at all.**

**Compute.** 3 biosamples x 3 seeds + K ablation x3, shuffle makes each step ~9x cost: ~6-8 t4-hours, < $4.

## 47. Fine-tuned vs frozen Caduceus

**Question.** Runs 37/38 tested frozen Caduceus embeddings (robust small gain; stacking H0). Does *task fine-tuning* the 7.7M-parameter model beat tuned 6-mer XGBoost at matched composition - and does its full-minus-matched gap show composition reliance?

**Design.** Fine-tune `kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16` (pinned revision from run 37) with a classification head: adapter-style (head + last-layer unfrozen) and full fine-tune, 1 kb windows, batch 8-16, lr 1e-4/3e-5 (both arms x both lrs, validation-selected), seeds 0/1/2, early stopping on validation AUROC patience 5, <= 10 epochs. Baselines: frozen-embedding XGBoost (run 37 protocol) and tuned 6-mer XGBoost. Ablation: evaluate on windows overlapping vs not overlapping the model's hg38 pretraining (run 37's overlap map).

**Rules.** R1: fine-tuned beats frozen by a bootstrap-positive margin at matched composition in >= 2 of 3 biosamples. R2 (composition): full-minus-matched gap reported against the same 0.03 bar; pass/fail stated. R3 (leakage): the matched gain must hold on non-overlapping windows; if it exists only on pretraining-overlapping windows, the verdict is "leakage, not learning".

**Compute.** ~20 short fine-tunes x 3 biosamples: ~8-10 t4-hours, < $5.

## 48. Cross-cell-type AlphaGenome conditioning + variant scoring

**Question.** With composition controlled, does AlphaGenome know *whose* regulatory element it is looking at?

**Design.** (a) Score each biosample's test windows (the exp 40 CSVs already hold within-cell scores) with the *other two* biosamples' DNase ontology terms (CL:0000900 / EFO:0002067 / EFO:0002784), same API protocol, per-window means; (b) score common SNPs overlapping test windows (rsIDs from dbSNP-based positions if available in-job; else skip (b) and record it). Metrics: within-cell minus cross-cell AUROC on the matched subsets; and the specificity contrast restricted to windows that are cCREs in exactly one biosample.

**Rules.** R1: within-cell beats best cross-cell with a bootstrap-positive margin in >= 2 of 3 biosamples = cell-type conditioning survives composition control. H0 = AlphaGenome's apparent specificity is composition-carried. R2 (reported): the rank correlation between AlphaGenome's specificity contrast and the benchmark's own specificity data (run 19's biosample-specific windows).

**Compute.** ~2x the exp 40 API volume (cached XGB predictions reused; XGB re-run on GPU): ~2-3 t4-hours + API, < $3.
