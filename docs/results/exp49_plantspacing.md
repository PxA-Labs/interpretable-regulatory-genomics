# Planted-spacing grammar probe on CIM's pair head (experiment 49)

Status: **complete.** Precommitted design and rules: `docs/research/exp49_53_plans.md` #49.
Job: exp49-full `6b2c3674` (2138s, GM12878 matched backgrounds, run-22 protocol). All numbers
from `PxALabs/irg-cim-runs/exp49_*.json` (22 files: 3 pairs x {presence + 6 spacings}).

## Result: **R1 = H0, a clean null.** CIM's pair head cannot represent spacing even when spacing
is the only signal.

- Pair-term contribution is exactly **+0.0000 at all six spacings for all three motif pairs**
  (GATA1::TAL1, JUN::FOS, SPI1::IRF8), all seeds; the spacing-vs-contribution slope is 0 with
  bootstrap CI [0, 0].
- The pair term is not merely weak, it is **dead**: `mean_abs_pairterm = 0.0` and full AUC
  equals ablated AUC to 7 decimals in every cell. The exact decomposition exposes this directly -
  a post-hoc analysis could not.
- The models can see the motifs: the presence gate passes (CNN 1.00, CIM >= 0.994). The **CNN
  solves the short-gap spacing task** (AUC 0.72 at g=10, 0.90-1.00 at g=5) while **CIM is at
  chance** (~0.50) wherever pair arrangement is the only signal; both are at chance at g >= 25.
- Positives and negatives share k-mer composition (`paired_13mer_composition_mean_absdiff` ~ 8e-4),
  so the CNN's short-gap success is arrangement, not composition.

## Interpretation and caveats

- Consistent with exp. 39's R4 (pair terms neutral on real data): the low-rank (a.z)(b.z) head
  as parameterised cannot fire on these data - the planted task is the sharpest possible test,
  and it fails by construction, not by noise.
- The CNN result shows the *task* is learnable at short gaps; the failure is specific to CIM's
  pair parameterisation (global occupancy products carry no positional information).
- Deviation (documented): no standalone TAL1 in the pinned JASPAR set -> GATA1 paired with
  TAL1::TCF3 (MA0091.2); orientations mixed per instance identically for both classes.
- cCRE-label circularity is irrelevant here (synthetic task); the result speaks to
  architecture, not biology.

Compute: one job, ~0.6 t4-hour. Write-up: this file; run record
`experiments/runs/20261224_irg-49-plantspacing/`.
