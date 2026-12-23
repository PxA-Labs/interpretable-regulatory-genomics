# Mini-AlphaGenome: does multi-track supervision reduce composition reliance? — precommitted plan (experiment 41)

Status: **research plan, nothing has been run.** Written 2026-12-13, after the maintainer chose the
"mini multi-track model" direction. Decision rules are fixed before any run.

## 1. Question and motivation

Single-task cCRE classifiers of every family in this repository lean heavily on low-order
composition (matched AUROCs 0.69-0.76; composition-only references 0.51-0.55 after full matching).
AlphaGenome and other sequence-to-function models are trained on **many molecular tracks at once**,
which is hypothesised to force representations beyond composition. This experiment asks whether that
hypothesis survives at small scale: does a compact model trained to predict several regulatory
tracks from sequence rely less on composition for the cCRE task than the same model trained on the
task alone?

## 2. Design

- **Tracks (5, all ENCODE, hg38, per biosample tcell/k562/gm12878):** DNase-seq, H3K4me3, H3K4me1,
  H3K27ac, H3K27me3. Track values are per-window means of the bigWig signal over the same 1,000 bp
  windows as the benchmark (bin-averaged, log1p-transformed, standardised per track). Track
  availability per biosample must be confirmed from ENCODE metadata before the run; a missing track
  drops that biosample's track count, reported as-is.
- **Model:** one compact CNN (ShallowCNN's convolution trunk: 128 filters of width 15, global max
  pooling) with a shared trunk and either (a) a single cCRE-classification head (single-task
  control) or (b) 5 regression heads plus the classification head, trained jointly
  (multi-task). Parameter count under 100k. Seeds 0/1/2, mean reported.
- **Protocol:** identical to the benchmark — chromosome split, GC-matched negatives, early stopping
  on validation cCRE AUROC, at most 60 epochs, evaluation on full, GC+CpG 8x8 matched, and
  repeat-matched test subsets.
- **Interpretation check:** the multi-task trunk's filters through the repo's FDR-controlled JASPAR
  matcher (`motif_fdr.md` protocol), reported against the single-task trunk's 0.4% rate.

## 3. Precommitted decision rules

Primary metric: matched (GC+CpG 8x8) test AUROC of the cCRE head, mean over seeds, per biosample.

- **R1 (main): H1** if the lower 95% bound of multi-task minus single-task (matched AUROC, paired
  window bootstrap B=2000 seed 0) is above 0 in at least 2 of 3 biosamples. H0 otherwise:
  "multi-track supervision does not reduce composition reliance at this scale" — a finding.
- **R2 (the actual question): pass** if the multi-task model's full-minus-matched AUROC gap is
  smaller than the single-task model's by at least 0.02 with a bootstrap interval excluding 0, in
  at least 2 of 3 biosamples. This is the shortcut-reliance claim; R1 alone does not establish it.
- **R3 (mechanism probe, no rule):** AUROC of a composition-only model (GC, CpG o/e, repeat)
  against the multi-task model's matched predictions; and the filter-to-JASPAR FDR match rate of
  both trunks. Reported for interpretation only.
- **R4 (control):** a multi-task variant with permuted track labels (track targets shuffled across
  windows within split, seed 0 only). If permuted-track training matches R1's gains, the gain is a
  regularisation artefact, not track information.

## 4. Compute, artefacts and blockers

- Compute: HF Jobs t4-small; label construction (bigWig pileup over ~330k windows x 5 tracks) about
  1 GPU-hour with pyBigWig; training 3 biosamples x 2 arms x 3 seeds + control about 4-6 t4-hours.
  Estimated under $4 of credit.
- Blocker: ENCODE bigWig accessions per biosample must be pinned from ENCODE metadata (file hashes
  recorded in the run.yaml, as in run 37) before labels are built.
- Outputs: per-window track labels -> `PxALabs/irg-multitrack-labels` (new private dataset);
  models -> `PxALabs/irg-cim-models` (or a sibling model repo); results -> run records +
  `PxALabs/irg-cim-runs`. Run record: `experiments/runs/20261213_irg-41-minitrack/`.

## 5. What this experiment cannot show

- Small scale: it tests the *hypothesis* about multi-task supervision, not AlphaGenome itself.
- Track means over 1 kb are coarse labels; finer resolutions could behave differently.
- cCRE labels and ENCODE tracks are circular (same consortium data); R2's shortcut-reliance claim
  is about the benchmark's composition axis only, not about biological mechanism.
