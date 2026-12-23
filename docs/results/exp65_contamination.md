# Negative-set contamination, three routes (experiment 65)

Status: **complete.** Precommitted design: `docs/research/exp64_67_plans.md` #65 (reported with
B=2000 intervals, no H rule). Jobs: exp65-full x3 (16-32 min each). Numbers from
`PxALabs/irg-cim-runs/contamination65_*.json`.

## Findings

- **Route (i) label overlap** (the known run-13 route): flags 3.6-5.0% of test negatives; removing
  them gives +0.007 to +0.012 matched AUROC (mostly CI-positive). The cheapest and most
  actionable route.
- **Route (ii) 8-mer spectrum similarity** flags ~49% of negatives (positive/negative median
  cosines are nearly identical); the matched set collapses to 244-376 rows and deltas become
  unstable (±0.03-0.13). The route is real but unusable as a filter at this threshold.
- **Route (iii) annotation leakage** (union ~48%): driven almost entirely by the V4 cCRE-registry
  sub-route (42-45% of negatives are cCREs of *some* biosample); DNase-peak overlap 1.2-8.0%;
  repeat fraction >= 0.4 in 14-20%.
- The **largest route varies by model** (iii-union / i / ii), so no single decontamination fixes
  all models - the manuscript's threats section should quote the per-route table.

## Caveats

- The pinned DNase experiments publish **bed.gz, not narrowPeak** (lab-custom ENCODE pipelines);
  used as the closest faithful variant, md5-pinned. Repeat threshold fixed at >= 0.4 (the repo's
  "repeat-rich" definition); any-overlap at > 0 would flag 77% of negatives.

Compute: ~$0.5. Write-up: this file; run record `experiments/runs/20261224_irg-65-contamination/`.
