# Experiment 70: hybrid (6-mer | CIM z-features) scaling curve

Status: **precommitted plan, written 2026-12-24 before any exp 70 run** (only the smoke
job, which carries no verdict, may precede this document's merge). Adapts exp 63
(`hf_jobs/63-hybrid/train.py`, plan `exp54_63_plans.md` #63); the evaluation protocol
(GC x CpG 8x8 matched test subset, mseed 0; full-split AUROC; `fast_auc`) and the
24-trial `rng(2301)` XGBoost search are copied verbatim from exp 63.

## 70. Does the CIM z-feature edge over 6-mers grow or shrink with training volume?

**Question.** At 100% training data exp 63 found the hybrid ([6-mer | CIM z-features])
beats the tuned 6-mer XGBoost at matched AUROC everywhere: paired hybrid-minus-kmer
margins CI-positive in all 9 (biosample, seed) cells, per-biosample seed-mean margins
+0.0179 (tcell) / +0.0066 (k562) / +0.0158 (gm12878). Is that edge a fixed offset, or
does it depend on how much labeled data the downstream XGBoost sees?

**Design.** Per biosample (tcell, k562, gm12878), one job walks the training-volume
axis: train fractions {1, 3, 10, 30, 100}% of the train split, both exp 63 arms
(`kmer`: tuned XGBoost on the 4096 normalized 6-mer counts; `hybrid`: the same search
on [6-mer | 128 CIM z-features], 4224 features). Z-features and 6-mer features are
computed ONCE per biosample on all rows and sliced per cell; the CIM is exp 39's
`{bio}_full_seed0` variant (seed 0 for every cell - the volume axis is the XGBoost's
training data, not the CIM choice), asserted `variant == "full"` from its meta.
Val/test splits are always full; only train rows are subsampled.

**Subsample rule (precommitted).** At fraction f < 100 the train subsample is
class-stratified: per class c in {pos, neg}, `n_c = max(1, round(f/100 * N_c))` rows
drawn without replacement by `np.random.default_rng(s * 10000 + f)` (so the
subsample keeps the full split's class balance; "balanced classes" = drawn per class
at the same fraction, not re-balanced to 50/50). f = 100 is the identity: the full
train split, no draw. The fit seed s in {0, 1, 2} varies only the subsample rng and
the booster seed.

**Search-once-then-refit (precommitted).** Per (biosample, fraction, arm): the
24-trial `rng(2301)` search (identical hyperparameter draws per trial across arms,
fractions and biosamples; XCAP 1500, XES 40, max_bin 128, trial booster seed 1000 + i)
runs ONCE on the seed-0 subsample and only selects the config (by val AUC on the full
val split). The selected config is then refit on the seed-s subsamples for s = 0/1/2
with the identical fit protocol (early stopping on the full val split, XCAP/XES as
above) and booster seed `1000 + trial + 100*s` - so the s = 0 refit retrains the
search's winning trial exactly (same data, same seed) and the (frac = 100, s = 0)
cell reproduces exp 63 seed 0; s = 1/2 quantify subsample/booster-seed variance only
(the CIM stays seed 0).

**Reported per cell.** Matched AUROC, full AUROC and full-minus-matched gap for every
(arm, fraction, fit-seed); per (fraction, arm) the search's val AUC, winning config
and 24 trial val AUCs; per (biosample, fraction) the paired window bootstrap
(hybrid - kmer matched AUROC on the s = 0 pair, B = 2000, `np.random.default_rng(0)`,
2.5/97.5 percentiles) plus the s = 0 matched predictions of both arms for offline
re-pairing. exp 63's seed-0 result for the biosample is embedded for the 100%
consistency check.

**Rules.** R1 (gating): the hybrid-minus-kmer margin is *positive* at a fraction if
the s = 0 paired-bootstrap lower bound is > 0; a biosample is *volume-robust* if the
margin is positive at EVERY fraction in {1, 3, 10, 30, 100}%; H1 = the edge is
volume-robust in >= 2 of 3 biosamples; H0 otherwise (the exp 63 edge is an artifact of
ample-data training, or otherwise volume-fragile). R2 (reported, no gate): the margin
trajectory per biosample, classified on the s = 0 point estimates by
Delta = margin(100%) - margin(1%): grows if Delta > +0.01, shrinks if Delta < -0.01,
flat if |Delta| <= 0.01 (0.01 ~ the exp 63 margin CI half-widths); the per-fraction
seed means (s = 0/1/2) are reported alongside as a robustness view, and the
per-fraction bootstrap CIs carry the uncertainty.

**Output.** One JSON per biosample -> `exp70_{bio}.json` in PxALabs/irg-cim-runs
(smoke: `smoke_exp70_{bio}.json`); script `hf_jobs/70-hybridscale/run.py`
(`python run.py BIOSAMPLE [LIMIT]`, LIMIT = per-split row cap for the smoke; never
set on full runs).

**Compute.** One job per biosample, t4-small: the fraction-weighted search cost is
~1.44x exp 63's both-arms search (~20-35 min) plus 30 refits and one z/6-mer feature
pass; ~45-90 min per biosample, ~3-4.5 t4-hours total, ~$1.5-2.5 (cap $4 / 8 t4-hours).
Smoke `exp70-smoke-tcell` (LIMIT 512, 2 trials/frac/arm, BOOT 100) first.
