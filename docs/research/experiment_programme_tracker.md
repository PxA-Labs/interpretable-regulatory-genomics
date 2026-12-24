# Experiment programme tracker (experiments 39-63)

Status: **living document.** One row per experiment; updated as jobs land. Decision rules live in
each experiment's plan doc (referenced in the Rules column) and are fixed before any run.
Costs are estimates; actuals recorded when the run completes.

| Exp | Short name | Rules doc | Status | Jobs (HF) | Est. cost | Results doc |
|---|---|---|---|---|---|---|
| 39 | CIM: composition-invariant motif-syntax model | `cim_model_plan.md` | **COMPLETE** (R1 H0, R2 FAIL, R3 PASS) | tcell/k562/gm12878 full2 COMPLETED | ~$1.5 | `docs/results/cim_model.md` |
| 40 | AlphaGenome under shortcut control | `alphagenome_baseline_plan.md` | **COMPLETE** (R1 H1 3/3, R2 PASS 3/3 - first to clear the invariance bar; R4 probe: score level composition-decodable 0.72-0.83 AUROC) | ag40-full x3 COMPLETED (tcell 6b2bf15cb, k562 6b2bf17f1, gm12878 6b2bf1a16) | ~$0.5 actual (API-bound CPU) | `docs/results/alphagenome_baseline.md` |
| 41 | Mini multi-track supervision | `minitrack_plan.md` | **COMPLETE** (R1 H0 3/3, R2 FAIL 3/3: multi-track supervision does not reduce composition reliance at this scale; permuted control on par - regularisation noise) | labels x3 (3-4m each) + exp41-train x3 COMPLETED (tcell 37m, k562 44m, gm12878 51m) | ~$3 (2.4 t4-h) | `docs/results/exp41_minitrack.md` |
| 42 | Full learning-curve grid (W4.4) | `learningcurves_full_plan.md` | **COMPLETE** (R1 H1 3/3 - crossover generalises: +0.019/+0.009/+0.016; R2 low-data gaps -0.11..-0.14; R3 monotone curves PASS 3/3; paired bootstrap approximated by seed SDs - deviation noted) | grid42-full x3 COMPLETED (tcell 1h58m, k562 2h35m, gm12878 2h40m) | ~$8.5 actual (7.1 t4-h) | `docs/results/exp42_learningcurves.md` |
| 43 | Caduceus + CNN stack/residual | `caduceus_cnn_plan.md` | **COMPLETE** (R1 H0 1/3 - stack does not beat the CNN; R2 PASS 3/3 - residual CNN adds +0.014-0.021 everywhere; R3 control holds) | exp43-full2 x3 COMPLETED (tcell 1h40m, k562 2h1m, gm12878 2h20m; first fleet transient-failed, relaunched) | ~$3 actual (~5 t4-h + ~2 t4-h failed fleet) | `docs/results/exp43_cadstack.md` |
| 44 | Cluster-control redraws | `cluster_redraws_plan.md` | **COMPLETE** (R1 FAIL: 0/15 draws CI-positive in every biosample/model - run 31's residual is an assignment artefact, claim weakened to "under the original assignment"; repro31 mechanism: label-cluster-size mix stays free under size/pos-count stratification; correction appended to cluster_control_w33.md) | first fleet (train-once shortcut) superseded; exp44-v2 x3 COMPLETED (tcell 3h3m, k562 4h1m, gm12878 4h45m) + repro job 6b2c80e2 | $5.23 actual (13.07 t4-h) | `docs/results/exp44_cluster_redraws.md` |
| 45 | Shuffle-ladder multi-seed | `shuffle_seeds_plan.md` | **COMPLETE (rerun)** (R1 PASS 3/3 every seed: CNN 6-let loss 14-25% vs XGB 0%; min margin 14.2 pp vs the 10 pp bar; block100 drops < 0.010 confirmed; first fleet invalid - coordinate bug fixed in PR #231, rerun approved) | exp45r-full x3 COMPLETED (tcell 6b2c91fd 49m, k562 6b2c92f6b 59m, gm12878 6b2c92f8b 1h17m); smoke 6b2c9194b | ~$1.24 rerun (original ~$1.3 wasted) | `docs/results/exp45_shuffleseeds.md` |
| 48 | Cross-cell AlphaGenome conditioning | `exp46_48_plans.md` #48 | **COMPLETE** (R1 H1 3/3: conditioning survives composition control, +0.006/+0.061/+0.120; D1 contrast concentrates on specific cCREs; R2 ordering agreement with run 19) | ag48-full x3 COMPLETED (tcell 6b2c371db, k562 6b2c371fb, gm12878 6b2c3721b) | ~$2.1 actual | `docs/results/exp48_crosscell.md` |
| 49 | Planted-spacing grammar probe | `exp49_53_plans.md` #49 | **COMPLETE** (R1 FAIL -> H0 stands: pair-term contribution +0.0000 at all spacings, slope CI [0,0]; presence gate pass) | smoke 6b2c34b3b (99s); exp49-full 6b2c3674 (2138s) | $0.24 actual | `docs/results/exp49_plantspacing.md` |
| 50 | Adversarial GC recovery from CIM features | `exp49_53_plans.md` #50 | **COMPLETE** (R1 PASS 3/3: CIM-2 adversarial R^2 0.04/-0.10/-0.02 vs CIM 0.53/0.68/0.86, margins +0.49/+0.78/+0.88; probe does not see the shrinkage; classification preserved) | smoke 6b2c34bc (29s); exp50-full: tcell 6b2c4866 (3875s), k562 6b2c4869 (4675s), gm12878 6b2c486b (4882s); CIM-2 trained in-job + uploaded | $1.49 actual | `docs/results/exp50_advgc.md` |
| 51 | Weak-label (DNase-peak) scaling | `exp49_53_plans.md` #51 | **COMPLETE** (weak pools cap below 3x-10x targets -> identity skips; matched AUROC does not rise at achievable volumes) | smoke 6b2c34c1 (105s); exp51-full x9 COMPLETED incl. 3 identity-skips (tcell 947/2054/135s, k562 1111/1277/153s, gm12878 1405/1816/141s) | $1.00 actual | `docs/results/exp51_weaklabels.md` |
| 52 | 10-seed variance decomposition | `exp49_53_plans.md` #52 | **COMPLETE** (R1: no headline gap stable - 7/10, 7/10, 8/10 sign reproduction; ensemble gaps +0.004/+0.007/+0.016, CI-positive in 2/3; CNN init noise dominates) | exp52-full x3 COMPLETED (tcell 6b2c3648, k562 6b2c364a, gm12878 6b2c364d) | ~$2 actual | `docs/results/exp52_variance.md` |
| 53 | Adversarial negative mining | `exp49_53_plans.md` #53 | **COMPLETE: R1 drop-branch** (hard negatives hurt everywhere; CIM loses most) | smokes 6b2c34cb (50s) + 6b2c3597 (43s); s1 x9 + s2 x9 COMPLETED (runtimes in job records; IDs 6b2c364f..6b2c42a3) | $2.58 actual | `docs/results/exp53_negmine.md` |
| 54 | Conservation-conditional evaluation | `exp54_63_plans.md` #54 | **COMPLETE: R1 PASS 3/3** (conserved bases carry signal; masking drops 0.04-0.09) | exp54-full x3 | ~$1.1 actual | `docs/results/exp54_conservation.md` |
| 55 | Methylation-conditioned matching | `exp54_63_plans.md` #55 | **COMPLETE** (R1 H1 on both available biosamples - every model family retains >= 90% of its signal under methylation-conditioned matching; k562+gm12878 only, no verified tcell WGBS) | exp55-full k562 6b2c3bb21, gm12878 6b2c3bb41 COMPLETED (~7m each) | ~$0.5 actual | `docs/results/exp55_methylation.md` |
| 56 | STARR/CRISPRi functional overlay | `exp54_63_plans.md` #56 | **COMPLETE** (STARR: overlapping intervals, XGB/CIM edge; CRISPRi: nobody beats base rate) | exp56-full | ~$0.3 actual | `docs/results/exp56_functional.md` |
| 57 | Attribution stability across seeds | `exp54_63_plans.md` #57 | **COMPLETE** (R1 PASS decisively - interpretation-by-construction is far more seed-stable than gradient attribution) | exp57-full x3 COMPLETED (tcell relaunched once after a transient registry-pull failure) | ~$0.4 actual | `docs/results/exp57_attribstability.md` |
| 58 | Per-class CIM decomposition | `exp54_63_plans.md` #58 | **COMPLETE** (per-class contribution decomposition with permutation nulls, inference only - no H rule; reported for interpretation) | exp58-full x3 COMPLETED | ~$0.3 actual | `docs/results/exp58_perclass.md` |
| 59 | Planted-motif calibration for CIM | `exp54_63_plans.md` #59 | **COMPLETE** (full grid passes; >= 7.3/10 motifs at the weakest cell) | exp59-full | ~$0.6 actual | `docs/results/exp59_calibration.md` |
| 60 | Small-scale SSL test | `exp54_63_plans.md` #60 | **COMPLETE** (R1 H0 3/3: SSL slightly worse than random-init -0.002..-0.004; shuffled control indistinguishable - no pretraining effect at this scale; one cell (gm12878/shuffled/s0) lost transiently, not rerun) | exp60-full x26 COMPLETED (6-15m each) | ~$2 actual (~4 t4-h) | `docs/results/exp60_ssl.md` |
| 61 | Long-context (2/4 kb) test | `exp54_63_plans.md` #61 | **COMPLETE** (R1 H0 for the CNN - 1 kb saturates; only XGB gains slightly, 2/3; gaps stay large at both lengths) | exp61-full x3 COMPLETED (tcell 52m, k562 1h10m, gm12878 1h16m) | ~$1.5 actual (2.6 t4-h) | `docs/results/exp61_longcontext.md` |
| 62 | Multi-biosample CIM | `exp54_63_plans.md` #62 | **COMPLETE** (R1 transfer-at-no-cost PASS in spirit - the joint model is never worse and slightly better; Spi1 forced into pooled seeds, rank 86) | exp62-full x3 COMPLETED (s2 relaunched once after a transient registry-pull failure) | ~$1 actual | `docs/results/exp62_jointcim.md` |
| 63 | Hybrid CIM -> XGBoost | `exp54_63_plans.md` #63 | **COMPLETE** (R1 H1 3/3 - CI-positive in all 9 cells; seed-mean margins +0.018/+0.007/+0.016; CIM features are complementary to k-mers) | exp63-full x9 COMPLETED (incl. reruns 6b2c535e1/6b2c535fb) | ~$2 actual (~4 t4-h) | `docs/results/exp63_hybrid.md` |

| 64 | Mechanistic invariance tests (MIT-style) | `exp64_67_plans.md` #64 | **COMPLETE** (R1 FAIL: all 3 models in 3/3 biosamples; probes 0.10-0.43x of AT sensitivity, needed >3x) | 6b2c400a1/6b2c400c1/6b2c400fb (tcell/k562/gm12878) | **$0.46** (68 min) | pending |
| 65 | Negative-set contamination, three routes | `exp64_67_plans.md` #65 | **COMPLETE** (routes quantified; largest route varies by model: iii-union/i-label/ii-8mer; route i removes 3.6-5.0% negs, +0.007..+0.012 AUROC) | 6b2c4016b/6b2c40181/6b2c401b1 (tcell/k562/gm12878) | **$0.48** (72 min) | pending |
| 66 | Sei/ChromBPNet under matched control | `exp64_67_plans.md` #66 | **COMPLETE** (R1 Sei PASS 3/3: +0.055..+0.137 vs tuned XGB, all CIs > 0; R1 ChromBPNet FAIL 0/3; R2 gap <= 0.03 fails for all incl. XGB) | 6b2c40231/6b2c4026b/6b2c40281 (tcell/k562/gm12878) | **$0.78** (117 min) | pending |
| 67 | Caduceus contextual-bias probe | `exp64_67_plans.md` #67 | **COMPLETE** (R1 H0 3/3: position-band R2 0.018-0.022 << 0.2; small CI-positive residual + gene-density signal reported; exp43 stack gains used the in-job proxy - exp43 full JSONs not yet on the Hub) | 6b2c44031/6b2c44061/6b2c4408 (tcell/k562/gm12878) | **$0.17** (25 min) | pending |
| 68 | Seed ensembles under the matched protocol | `exp68_plan.md` | **COMPLETE** (R2 PASS 3/3 - first CNN config with CI-positive wins over tuned XGB everywhere; R1 PASS 2/3 vs oracle seed (T cell misses by 0.0004), 3/3 vs val-selected; R3: gap ~= seed mean - averaging buys accuracy, not invariance) | exp68-full x3 COMPLETED (tcell 1.06h, k562 1.24h, gm12878 1.27h); smoke 6b2cb92bb | ~$1.5 actual (3.7 t4-h) | `docs/results/exp68_ensembles.md` |
| 69 | AlphaGenome invariance under 2/4 kb context scaling | `exp69_plan.md` | **COMPLETE** (R1 PASS 3/3: gaps 0.005-0.029 at both lengths, all six cells below the 0.03 bar - invariance survives context scaling; R2: accuracy dilutes with length, invariance does not) | exp69-full x3 COMPLETED (tcell 19m, k562 19m, gm12878 21m); smoke 6b2cbff5b | ~$0.5 actual (1.4h cpu-upgrade) | `docs/results/exp69_agcontext.md` |
| 70 | Hybrid (6-mer | CIM z) scaling curve | `exp70_plan.md` | **COMPLETE** (R1 PASS 3/3 volume-robust, all 15 cells CI-positive; R2: edge SHRINKS with volume - largest at 1% data, +0.029..+0.053; reproduces exp 63 to 4 decimals) | exp70-full x3 COMPLETED (tcell 38m, k562 48m, gm12878 1h03m); smoke 6b2cb9921 | ~$1.3 actual (2.5 t4-h) | `docs/results/exp70_hybridscale.md` |

Programme total (39-67): roughly $62 of GPU credit, inside the window that expires 2026-12-25.

## Concurrency policy

HF jobs queue automatically when the t4 pool is saturated (jobs sit in SCHEDULING), so every
experiment may submit its full runs; the queue serialises naturally. Cap enforced by policy:
at most ~12 RUNNING jobs at a time; a fleet that oversubscribes waits, it does not fail.

## Full-run job IDs (experiments 54-59, submitted 2026-12-23, smoke-first per the house rules)

| Exp | Jobs (HF Jobs, purvansh01 namespace) |
|---|---|
| 54 | Conservation-conditional evaluation | `exp54_63_plans.md` #54 | **COMPLETE: R1 PASS 3/3** (conserved bases carry signal; masking drops 0.04-0.09) | exp54-full x3 | ~$1.1 actual | `docs/results/exp54_conservation.md` |
| 55 | Methylation-conditioned matching | `exp54_63_plans.md` #55 | **COMPLETE** (R1 H1 on both available biosamples - every model family retains >= 90% of its signal under methylation-conditioned matching; k562+gm12878 only, no verified tcell WGBS) | exp55-full k562 6b2c3bb21, gm12878 6b2c3bb41 COMPLETED (~7m each) | ~$0.5 actual | `docs/results/exp55_methylation.md` |
| 56 | STARR/CRISPRi functional overlay | `exp54_63_plans.md` #56 | **COMPLETE** (STARR: overlapping intervals, XGB/CIM edge; CRISPRi: nobody beats base rate) | exp56-full | ~$0.3 actual | `docs/results/exp56_functional.md` |
| 57 | Attribution stability across seeds | `exp54_63_plans.md` #57 | **COMPLETE** (R1 PASS decisively - interpretation-by-construction is far more seed-stable than gradient attribution) | exp57-full x3 COMPLETED (tcell relaunched once after a transient registry-pull failure) | ~$0.4 actual | `docs/results/exp57_attribstability.md` |
| 58 | Per-class CIM decomposition | `exp54_63_plans.md` #58 | **COMPLETE** (per-class contribution decomposition with permutation nulls, inference only - no H rule; reported for interpretation) | exp58-full x3 COMPLETED | ~$0.3 actual | `docs/results/exp58_perclass.md` |
| 59 | Planted-motif calibration for CIM | `exp54_63_plans.md` #59 | **COMPLETE** (full grid passes; >= 7.3/10 motifs at the weakest cell) | exp59-full | ~$0.6 actual | `docs/results/exp59_calibration.md` |

Smoke evidence (all uploads verified in `PxALabs/irg-cim-runs`): exp54 `smoke_exp54_tcell.json`
(smoke5 job `6b2c376d1ba84414f28d0ed0`), exp55 `smoke_exp55_k562.json`, exp56 `smoke_exp56_result.json`,
exp57 `smoke_exp57_tcell.json`, exp58 `smoke_exp58_k562.json`, exp59 `smoke_exp59_result.json`.

## Update rule for this file

When a fleet lands: set Status, paste job IDs, replace the cost estimate with the actual
(seconds are in each job's logs), and fill the Results-doc cell once `docs/results/<name>.md`
exists. The registry (`experiments/REGISTRY.md`) gets its row when the write-up lands, per
CONTRIBUTING.md.
