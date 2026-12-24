# Adversarial GC recovery from CIM features (experiment 50)

Status: **complete.** Precommitted design and rules: `docs/research/exp49_53_plans.md` #50.
Jobs: exp50-full x3 (tcell `6b2c4866`, k562 `6b2c4869`, gm12878 `6b2c486b`), all COMPLETED.
Numbers from `PxALabs/irg-cim-runs/exp50_{bio}.json`.

## Result: **R1 = PASS in 3/3 — round-2 standardisation provably shrinks the composition channel.**

A gradient-reversal adversary (MLP on the 128 z-features, GC z-scored, best-val checkpoint)
recovers GC from the three CIM variants at these test R^2:

| adversarial GC R^2 | T cell | K562 | GM12878 |
|---|---|---|---|
| CIM (round-1 standardisation) | 0.525 | 0.681 | 0.857 |
| **CIM-2 (shuffle-null standardisation, exp 46)** | **0.039** | **-0.101** | **-0.020** |
| nostd (raw-maxes ablation) | 0.790 | 0.848 | -0.238 (failed to train) |

Bootstrap margins (CIM minus CIM-2, B=2000): **+0.486** [+0.472, +0.499], **+0.782**
[+0.765, +0.800], **+0.877** [+0.858, +0.895] — all positive, PASS at the >= 2-of-3 bar in
all three biosamples. Under adversarial pressure, essentially nothing about GC remains in
CIM-2's features (R^2 <= 0.04 or negative), while CIM's features give half to most of GC
away.

Classification is preserved: matched AUROC moves at most +/- 0.004 from before to after
the adversary in every variant and biosample — the adversary removes recoverable GC
without hurting the task.

## Nuances (reported, no rule)

- **The static probe does not see the shrinkage.** A frozen-feature probe (no adversarial
  pressure) reads CIM-2 as slightly *more* GC-decodable than CIM (probe R^2 CIM
  0.055 / -0.076 / -0.109 vs CIM-2 0.069 / -0.010 / -0.056; margins CI-negative). The
  composition channel in CIM-2 is not gone from the static read-out — it is *unusable
  under pressure*. Both probes sit far below the adversary's R^2 on CIM, so most of CIM's
  leak is adversarially reachable but not linearly probeable.
- **Round-1 standardisation already helps.** Against nostd (raw-maxes), the adversary
  recovers GC best in T cell and K562 (0.790 / 0.848). The GM12878 nostd adversary failed
  to train (-0.238) — recorded as instability, not evidence.

Deviations (documented by the running agent): CIM-2 models were absent at launch and were
trained in-job per the exp-46 recipe (K=8, seed 0), then uploaded to
`PxALabs/irg-cim-models` under the standard names for exp 46; the adversary protocol is a
frozen-feature probe plus a joint GRL head with R1 applied on the adversarial R^2; two
in-flight fixes preceded the fleet (an OOM in the full-scale shuffle exactness check on
the 16GB T4, chunked; a NameError on the in-job CIM-2 wiring).

Compute: 3 t4-small jobs, ~3.7 t4-hours, $1.49 credits. Write-up: this file; run record
`experiments/runs/20261224_irg-50-advgc/`.
