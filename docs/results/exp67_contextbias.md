# Caduceus contextual-bias probe (experiment 67)

Status: **complete.** Precommitted design and rules: `docs/research/exp64_67_plans.md` #67.
Jobs: exp67-full x3 (3-5 min each). Numbers from `PxALabs/irg-cim-runs/contextbias67_*.json`.

## Result: **R1 H0 in 3/3** - the cached Caduceus embeddings are position-context-clean for our
purposes, unlike the SegmentNT-style bias the NAR 2026 paper reports.

- Position-band (25 Mb) ridge decodability from the **pretrained** embeddings: R^2 0.018-0.022,
  far below the 0.2 bar. The pretrained-minus-random difference is CI-positive but tiny
  (+0.005 [0.003, 0.007]); after conditioning on a composition model the residual position
  decodability is R^2 0.013 vs 0.006-0.009 random.
- **Gene density is a real contextual signal** (real UCSC refGene per-window gene counts, fetched
  in-job - no proxy needed): R^2 0.156-0.171 pretrained vs 0.116-0.124 random; TSS counts similar.
  Below R1's scope but worth a caveat in the manuscript: some non-sequence context leaks into the
  embeddings through gene-density-correlated sequence.
- Part (c) used the precommitted in-job proxy stack (exp 43's full results were not yet on the
  Hub at run time); flagged `method: injob_proxy_fixed_config_xgb` in every JSON, gains 0.0002 to
  0.0063. The cross-biosample correlation (n=3) is descriptive only. Re-run against exp 43's real
  numbers cheaply when they land.

## Caveats

- "Context" here means chromosomal position bands and gene density; other contextual axes (e.g.
  mappability, replication timing) were not probed.

Compute: ~$0.2. Write-up: this file; run record `experiments/runs/20261224_irg-67-contextbias/`.
