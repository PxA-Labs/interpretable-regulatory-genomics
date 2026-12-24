# Mini-AlphaGenome: multi-track supervision vs composition reliance (experiment 41)

Status: **complete.** Precommitted design and rules: `docs/research/minitrack_plan.md`.
Jobs: exp41-labels x3 + exp41-train x3 (tcell 37m, k562 44m, gm12878 51m), all COMPLETED.
Numbers from `PxALabs/irg-cim-runs/{bio}_{single,multi}_seed{0,1,2}.json` and
`{bio}_permuted_seed0.json`.

The question behind this experiment is the one the maintainer posed as "can we build
something like AlphaGenome in miniature": does a compact model that must predict several
regulatory tracks at once (DNase, H3K4me3, H3K4me1, H3K27ac, H3K27me3 over the same 1kb
windows) rely *less* on composition for the cCRE task than the same trunk trained on the
cCRE head alone?

## Result: **R1 = H0 in 3/3, R2 = FAIL in 3/3 — multi-track supervision neither helps
matched AUROC nor reduces composition reliance at this scale.**

Matched (GC+CpG 8x8) test AUROC, mean over 3 seeds:

| biosample | single-task | multi-task | multi - single |
|---|---|---|---|
| T cell | 0.7501 ± 0.0015 | 0.7472 ± 0.0050 | **-0.0029** |
| K562 | 0.7683 ± 0.0036 | 0.7634 ± 0.0043 | **-0.0049** |
| GM12878 | 0.7552 ± 0.0034 | 0.7558 ± 0.0010 | +0.0006 |

Full-minus-matched gaps (the shortcut-reliance measure; R2 needed the multi-task gap
smaller by >= 0.02):

| biosample | single gap | multi gap | single - multi |
|---|---|---|---|
| T cell | 0.1366 | 0.1387 | -0.0021 |
| K562 | 0.0969 | 0.0987 | -0.0018 |
| GM12878 | 0.0829 | 0.0811 | +0.0018 |

Every difference is an order of magnitude below the precommitted bar, sign-inconsistent,
and within the seed-noise scale that experiment 52 established for this protocol
(sub-0.01 AUROC single-seed comparisons under-resolve).

**The permuted control agrees (R4).** With track targets shuffled across windows
(seed 0), the model performs on par with or better than both real arms (matched AUROC
0.7495 / 0.7720 / 0.7524 vs single means 0.7501 / 0.7683 / 0.7552) - whatever the tiny
arm differences are, they look like regularisation noise, not track information.

## Reading

At this scale (one conv trunk, ~330k windows, 5 coarse per-window track means),
forcing the model to also predict histone marks and DNase does not buy any
composition-invariance for the cCRE task. The AlphaGenome-style advantage observed in
experiment 40 (invariance gaps 0.007-0.024) is therefore not a generic property of
multi-track supervision: it needs the scale, the context, or both. That sharpens the
programme's story: nothing we have built or tuned at small scale - architectural
standardisation (39), round-2 standardisation (46/50, which shrinks the *channel* but
not the gap), hard negatives (53), weak labels (51), or multi-track heads (41) - closes
the invariance gap; only the very large pretrained model does.

Deviations (documented): per-window predictions were not persisted, so the precommitted
paired window bootstrap (B=2000) could not be run; R1/R2 are assessed on seed means with
seed SDs (ddof=1). R3's composition-only probe and JASPAR FDR match would need the same
per-window scores and are recorded as a follow-up gap. The first train submission was
canceled and resubmitted after the labels revision (smoke passed first).

Compute: labels ~0.2 + train ~2.2 t4-hours, ~$3 credits. Write-up: this file; run record
`experiments/runs/20261224_irg-41-minitrack/`. Labels: `PxALabs/irg-multitrack-labels`.
