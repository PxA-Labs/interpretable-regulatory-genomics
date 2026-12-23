# Experiment programme tracker (experiments 39-63)

Status: **living document.** One row per experiment; updated as jobs land. Decision rules live in
each experiment's plan doc (referenced in the Rules column) and are fixed before any run.
Costs are estimates; actuals recorded when the run completes.

| Exp | Short name | Rules doc | Status | Jobs (HF) | Est. cost | Results doc |
|---|---|---|---|---|---|---|
| 39 | CIM: composition-invariant motif-syntax model | `cim_model_plan.md` | **COMPLETE** (R1 H0, R2 FAIL, R3 PASS) | tcell/k562/gm12878 full2 COMPLETED | ~$1.5 | `docs/results/cim_model.md` |
| 40 | AlphaGenome under shortcut control | `alphagenome_baseline_plan.md` | running (API scored; XGB phase) | ag40-full x3 | ~$0.5 | pending |
| 41 | Mini multi-track supervision | `minitrack_plan.md` | training (labels done, md5-verified) | exp41-train x3 | ~$3 | pending |
| 42 | Full learning-curve grid (W4.4) | `learningcurves_full_plan.md` | running (smoke passed) | grid42-full x3 | ~$12 | pending |
| 43 | Caduceus + CNN stack/residual | `caduceus_cnn_plan.md` | running | exp43-full x3 | ~$2.5 | pending |
| 44 | Cluster-control redraws | `cluster_redraws_plan.md` | queued/running | exp44-full x3 | ~$1.5 | pending |
| 45 | Shuffle-ladder multi-seed | `shuffle_seeds_plan.md` | running (smoke passed; full fleet queued) | exp45-smoke 6b2c3145 (COMPLETED 46s); exp45-full: tcell 6b2c3298, k562 6b2c329b, gm12878 6b2c329d | ~$1.3 | pending |
| 46 | CIM-2 shuffle-null standardisation | `exp46_48_plans.md` #46 | running (smoke passed; full runs launched) | cim2-full x3: 6b2c3150b (tcell), 6b2c3153b (k562), 6b2c31561 (gm12878) | ~$4 | pending |
| 47 | Fine-tuned vs frozen Caduceus | `exp46_48_plans.md` #47 | running (smoke passed; wave-1 launched: 4 arms/lrs x seed 0; wave-2 = winner x seeds 1/2 after validation selection) | ft-full x3: 6b2c3430b (tcell), 6b2c3432b (k562), 6b2c3434b (gm12878) | ~$5 | pending |
| 48 | Cross-cell AlphaGenome conditioning | `exp46_48_plans.md` #48 | running (smoke passed; full runs launched) | ag48-full x3: 6b2c371db (tcell), 6b2c371fb (k562), 6b2c3721b (gm12878) | ~$3 | pending |
| 49 | Planted-spacing grammar probe | `exp49_53_plans.md` #49 | **COMPLETE: R1 H0** (pair head dead; CNN solves short gaps) | exp49-full 6b2c3674 | ~$0.6 actual | `docs/results/exp49_plantspacing.md` |
| 50 | Adversarial GC recovery from CIM features | `exp49_53_plans.md` #50 | running (smoke passed; full fleet queued) | exp50-smoke 6b2c34bc (COMPLETED 29s); exp50-full: tcell 6b2c3618, k562 6b2c361b, gm12878 6b2c361f | ~$1 | pending  |
| 51 | Weak-label (DNase-peak) scaling | `exp49_53_plans.md` #51 | **COMPLETE: R1 H0** (achieved volumes 1.12-2.75x only; 10x identity-skipped) | exp51-full x9 | ~$1 actual | `docs/results/exp51_weaklabels.md` |
| 52 | 10-seed variance decomposition | `exp49_53_plans.md` #52 | running (smoke passed; full fleet queued) | exp52-smoke 6b2c357f (COMPLETED 41s); exp52-full: tcell 6b2c3648, k562 6b2c364a, gm12878 6b2c364d | ~$2 | pending  |
| 53 | Adversarial negative mining | `exp49_53_plans.md` #53 | running (both smokes passed; stage-1 fleet queued, stage-2 follows each stage-1) | exp53-smoke s1 6b2c34cb (COMPLETED 50s) + s2 6b2c3597 (COMPLETED 43s); exp53-s1 x9: tcell 6b2c364f/6b2c3651/6b2c3654, k562 6b2c3656/6b2c365a/6b2c365c, gm12878 6b2c365e/6b2c3660/6b2c3663; s2 x9 launched as each s1 lands | ~$3 | pending  |
| 54 | Conservation-conditional evaluation | `exp54_63_plans.md` #54 | running (smoke passed; full runs queued) | exp54-full tcell/k562/gm12878 | ~$2 | pending |
| 55 | Methylation-conditioned matching | `exp54_63_plans.md` #55 | **COMPLETE: R1 H1** on both available biosamples (T cell: no verified WGBS) | exp55-full k562/gm12878 | ~$0.2 actual | `docs/results/exp55_methylation.md` |
| 56 | STARR/CRISPRi functional overlay | `exp54_63_plans.md` #56 | running (smoke passed; full run queued) | exp56-full | ~$0.7 | pending |
| 57 | Attribution stability across seeds | `exp54_63_plans.md` #57 | **COMPLETE: R1 PASS** all three (CIM overlap 0.9-1.0 vs CNN Spearman ~0.37) | exp57-full x3 | ~$0.25 actual | `docs/results/exp57_attribstability.md` |
| 58 | Per-class CIM decomposition | `exp54_63_plans.md` #58 | **COMPLETE** (reported: PLS GC-box signature; SPI1 case recorded) | exp58-full x3 | ~$0.25 actual | `docs/results/exp58_perclass.md` |
| 59 | Planted-motif calibration for CIM | `exp54_63_plans.md` #59 | running (smoke passed; full 12-cell grid queued, no cut needed) | exp59-full | ~$1.5 | pending |
| 60 | Small-scale SSL test | `exp54_63_plans.md` #60 | running (smoke passed; ssl/random/shuffled x 3 seeds) | exp60-full x27 (queued/running) | ~$2 | pending |
| 61 | Long-context (2/4 kb) test | `exp54_63_plans.md` #61 | running (smoke passed; hg38 chromFa tarball pinned, midsection match 1.0) | exp61-full x3 (tcell/k562/gm12878) | ~$1.5 | pending |
| 62 | Multi-biosample CIM | `exp54_63_plans.md` #62 | **COMPLETE: R1 pass-with-gains; R2 PASS with caveat** | exp62-full x3 | ~$1 actual | `docs/results/exp62_jointcim.md` |
| 63 | Hybrid CIM -> XGBoost | `exp54_63_plans.md` #63 | running (smoke passed; 6-mer vs 6-mer|z arms, 24-trial search) | exp63-full x9 (3 bios x seeds 0-2) | ~$2 | pending |

| 64 | Mechanistic invariance tests (MIT-style) | `exp64_67_plans.md` #64 | pending launch | - | ~$2 | pending |
| 65 | Negative-set contamination, three routes | `exp64_67_plans.md` #65 | pending launch | - | ~$1.5 | pending |
| 66 | Sei/ChromBPNet under matched control | `exp64_67_plans.md` #66 | pending launch | - | ~$3 | pending |
| 67 | Caduceus contextual-bias probe | `exp64_67_plans.md` #67 | pending launch | - | ~$0.5 | pending |

Programme total (39-67): roughly $62 of GPU credit, inside the window that expires 2026-12-25.

## Concurrency policy

HF jobs queue automatically when the t4 pool is saturated (jobs sit in SCHEDULING), so every
experiment may submit its full runs; the queue serialises naturally. Cap enforced by policy:
at most ~12 RUNNING jobs at a time; a fleet that oversubscribes waits, it does not fail.

## Full-run job IDs (experiments 54-59, submitted 2026-12-23, smoke-first per the house rules)

| Exp | Jobs (HF Jobs, purvansh01 namespace) |
|---|---|
| 54 | tcell `6b2c3bab1ba84414f28d159b`, k562 `6b2c3badb24e6835cb624276`, gm12878 `6b2c3baf1ba84414f28d15a8` |
| 55 | Methylation-conditioned matching | `exp54_63_plans.md` #55 | **COMPLETE: R1 H1** on both available biosamples (T cell: no verified WGBS) | exp55-full k562/gm12878 | ~$0.2 actual | `docs/results/exp55_methylation.md` |
| 56 | `6b2c3bb9b24e6835cb624290` |
| 57 | Attribution stability across seeds | `exp54_63_plans.md` #57 | **COMPLETE: R1 PASS** all three (CIM overlap 0.9-1.0 vs CNN Spearman ~0.37) | exp57-full x3 | ~$0.25 actual | `docs/results/exp57_attribstability.md` |
| 58 | Per-class CIM decomposition | `exp54_63_plans.md` #58 | **COMPLETE** (reported: PLS GC-box signature; SPI1 case recorded) | exp58-full x3 | ~$0.25 actual | `docs/results/exp58_perclass.md` |
| 59 | `6b2c3bcdb24e6835cb6242cc` |

Smoke evidence (all uploads verified in `PxALabs/irg-cim-runs`): exp54 `smoke_exp54_tcell.json`
(smoke5 job `6b2c376d1ba84414f28d0ed0`), exp55 `smoke_exp55_k562.json`, exp56 `smoke_exp56_result.json`,
exp57 `smoke_exp57_tcell.json`, exp58 `smoke_exp58_k562.json`, exp59 `smoke_exp59_result.json`.

## Update rule for this file

When a fleet lands: set Status, paste job IDs, replace the cost estimate with the actual
(seconds are in each job's logs), and fill the Results-doc cell once `docs/results/<name>.md`
exists. The registry (`experiments/REGISTRY.md`) gets its row when the write-up lands, per
CONTRIBUTING.md.
