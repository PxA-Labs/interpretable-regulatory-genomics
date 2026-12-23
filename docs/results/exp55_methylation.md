# Methylation-conditioned matching (experiment 55)

Status: **complete (two of three biosamples).** Precommitted design and rules:
`docs/research/exp54_63_plans.md` #55. Jobs: exp55-full k562 `6b2c3bb21` + gm12878 `6b2c3bb41`
(~7 min each). Numbers from `PxALabs/irg-cim-runs/exp55_*.json`.

## Result: **R1 = H1 on both available biosamples** - every model family retains >= 90% of its
double-matched AUROC after adding CpG methylation as a third matching axis. But the axis is not
free: matching on methylation costs real AUROC, most in GM12878.

| biosample | model | double (GC x CpG o/e) | triple (+ methylation) | delta [95% CI] | keeps >= 90%? |
|---|---|---|---|---|---|
| K562 | XGB 6-mer | 0.7698 | 0.7374 | -0.032 [-0.041, -0.024] | yes |
| K562 | ShallowCNN | 0.7756 | 0.7409 | -0.035 [-0.043, -0.026] | yes |
| K562 | CIM | 0.7032 | 0.6654 | -0.038 [-0.047, -0.028] | yes |
| GM12878 | XGB 6-mer | 0.7545 | 0.6807 | -0.074 [-0.085, -0.063] | yes |
| GM12878 | ShallowCNN | 0.7701 | 0.6971 | -0.073 [-0.083, -0.063] | yes |
| GM12878 | CIM | 0.7124 | 0.6469 | -0.066 [-0.076, -0.056] | yes |

- Methylation is a genuine third composition axis: positives are hypomethylated vs negatives
  (mean M 0.13-0.19 vs 0.46-0.57) even inside GC+CpG-matched subsets, and removing that axis
  costs 0.03 (K562) to 0.07 (GM12878) AUROC for every family.
- The precommitted rule ("at least one family keeps >= 90% ... in >= 2 of 3 biosamples") is met
  on **both biosamples with verified WGBS data**; the rule's third biosample (T cell) has no
  verified WGBS accession (run 28) and was skipped, documented by the jobs.

## Interpretation and caveats

- Sharpens the CpG-circularity story (`cpg_bio_followup.md`): methylation is the *mechanism*
  behind part of the CpG o/e axis - all families lean on it, CIM most in relative terms.
- The double-matched reference is computed both as the standard 8x8 and as a 6x6 on the same
  methylation-valid pool, so the double-vs-triple delta isolates the methylation axis alone.
- All predictions re-derived from the published saved weights (exp 42/45 protocol); no retraining
  entered the comparison.

Compute: ~0.2 t4-hours total. Write-up: this file; run record
`experiments/runs/20261224_irg-55-methylation/`.
