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
| 45 | Shuffle-ladder multi-seed | `shuffle_seeds_plan.md` | building | - | ~$1.5 | pending |
| 46 | CIM-2 shuffle-null standardisation | `exp46_48_plans.md` #46 | pending launch | - | ~$4 | pending |
| 47 | Fine-tuned vs frozen Caduceus | `exp46_48_plans.md` #47 | pending launch | - | ~$5 | pending |
| 48 | Cross-cell AlphaGenome conditioning | `exp46_48_plans.md` #48 | pending launch | - | ~$3 | pending |
| 49 | Planted-spacing grammar probe | `exp49_53_plans.md` #49 | pending launch | - | ~$1.5 | pending |
| 50 | Adversarial GC recovery from CIM features | `exp49_53_plans.md` #50 | pending launch | - | ~$1 | pending |
| 51 | Weak-label (DNase-peak) scaling | `exp49_53_plans.md` #51 | pending launch | - | ~$3 | pending |
| 52 | 10-seed variance decomposition | `exp49_53_plans.md` #52 | pending launch | - | ~$2 | pending |
| 53 | Adversarial negative mining | `exp49_53_plans.md` #53 | pending launch | - | ~$3 | pending |
| 54 | Conservation-conditional evaluation | `exp54_63_plans.md` #54 | pending launch | - | ~$2 | pending |
| 55 | Methylation-conditioned matching | `exp54_63_plans.md` #55 | pending launch | - | ~$1.5 | pending |
| 56 | STARR/CRISPRi functional overlay | `exp54_63_plans.md` #56 | pending launch | - | ~$1.5 | pending |
| 57 | Attribution stability across seeds | `exp54_63_plans.md` #57 | pending launch | - | ~$1.5 | pending |
| 58 | Per-class CIM decomposition | `exp54_63_plans.md` #58 | pending launch | - | ~$0.5 | pending |
| 59 | Planted-motif calibration for CIM | `exp54_63_plans.md` #59 | pending launch | - | ~$2 | pending |
| 60 | Small-scale SSL test | `exp54_63_plans.md` #60 | pending launch | - | ~$3 | pending |
| 61 | Long-context (2/4 kb) test | `exp54_63_plans.md` #61 | pending launch | - | ~$3 | pending |
| 62 | Multi-biosample CIM | `exp54_63_plans.md` #62 | pending launch | - | ~$2 | pending |
| 63 | Hybrid CIM -> XGBoost | `exp54_63_plans.md` #63 | pending launch | - | ~$1.5 | pending |

| 64 | MIT-style mechanistic invariance | `exp64_67_plans.md` #64 | **COMPLETE: R1 FAIL** for all 3 models in 3/3 biosamples (probe/AT ratios 0.10-0.43 vs the 3x bar) - composition, not positional logic, moves every model | exp64-full x3 | ~$0.5 actual | `docs/results/exp64_mit.md` |
| 65 | Negative-set contamination, three routes | `exp64_67_plans.md` #65 | **COMPLETE** (route i: 3.6-5.0% flagged, +0.007-0.012 AUROC; route ii/iii flag ~49%/48%, largest route varies by model) | exp65-full x3 | ~$0.5 actual | `docs/results/exp65_contamination.md` |
| 66 | Sei/ChromBPNet under matched control | `exp64_67_plans.md` #66 | **COMPLETE: Sei R1 PASS 3/3** (+0.055/+0.137/+0.091 matched vs tuned XGB); ChromBPNet R1 0/3 (-0.021 to -0.066); R2 gap FAIL for all scores incl. XGB | exp66-full x3 | ~$0.8 actual | `docs/results/exp66_pretrained.md` |
| 67 | Caduceus contextual-bias probe | `exp64_67_plans.md` #67 | **COMPLETE: R1 H0 3/3** (position-band R2 0.018-0.022 << 0.2; gene density real but small, R2 0.16-0.17) | exp67-full x3 | ~$0.2 actual | `docs/results/exp67_contextbias.md` |

Programme total (39-67): roughly $62 of GPU credit, inside the window that expires 2026-12-25.

## Concurrency policy

HF jobs queue automatically when the t4 pool is saturated (jobs sit in SCHEDULING), so every
experiment may submit its full runs; the queue serialises naturally. Cap enforced by policy:
at most ~12 RUNNING jobs at a time; a fleet that oversubscribes waits, it does not fail.

## Update rule for this file

When a fleet lands: set Status, paste job IDs, replace the cost estimate with the actual
(seconds are in each job's logs), and fill the Results-doc cell once `docs/results/<name>.md`
exists. The registry (`experiments/REGISTRY.md`) gets its row when the write-up lands, per
CONTRIBUTING.md.
