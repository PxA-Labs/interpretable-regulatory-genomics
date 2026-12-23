# Per-class CIM decomposition (experiment 58)

Status: **complete.** Precommitted design: `docs/research/exp54_63_plans.md` #58 (reported with
permutation nulls, no H rule). Jobs: exp58-full x3. Numbers from `PxALabs/irg-cim-runs/exp58_*.json`.

## Headline findings (inference only, no retraining)

- **Promoter-like elements show the expected GC-box signature.** In T cell, the PLS class's
  mean named contributions are dominated by the SP/KLF GC-box family (SP9 +3.33, Zbtb2 +3.56,
  KLF10 +1.07, KLF1 +0.99 among the largest), consistent with CpG-island promoter biology.
  pELS and dELS contributions are spread across other factors (full per-class tables in the
  JSONs, with 1,000-draw class-permutation nulls per motif).
- **The GM12878 model exercises the pre-specified SPI1 case** (job exp58-full-gm12878):
  per-class SPI1 contributions and their permutation-null intervals are recorded in
  `exp58_gm12878.json` (`spi1_check`).
- Class attachment is exact: positives joined to the DATA_CARD-pinned per-biosample cCRE files
  by midpoint containment (verified 7,932/7,932 on K562 before launch); matched test counts
  per class - T cell PLS 910 / pELS 916 / dELS 1,136 (+ background 3,257 / other positive 295).

## How to read these tables

- Values are mean named per-motif contributions of the exp-39 CIM fleet on matched test
  windows, by cCRE class. Because CIM's logit is an exact sum, these are literal terms, not
  attributions.
- Each top motif carries a class-label permutation null (1,000 draws); the nulls are in the
  JSONs and should be quoted alongside any single-motif claim.
- The result is descriptive biology-consistency: it shows the decomposition *can* be read
  per class, not that the motifs cause the class.

Compute: ~0.25 t4-hours. Write-up: this file; run record
`experiments/runs/20261224_irg-58-perclass/`.
