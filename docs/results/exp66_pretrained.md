# Sei and ChromBPNet under composition-matched control (experiment 66)

Status: **complete.** Precommitted design and rules: `docs/research/exp64_67_plans.md` #66.
Jobs: exp66-full x3 (25-37 min each). Numbers from `PxALabs/irg-cim-runs/pretrained66_*.json`;
per-window scores in the new private dataset `PxALabs/irg-pretrained-scores`.

## Result: **Sei survives composition control - R1 PASS 3/3. ChromBPNet does not - R1 0/3.**

Matched (GC+CpG) test AUROC vs the tuned 6-mer XGBoost baseline (paired bootstrap, B=2000):

| biosample | Sei (group-mean score) | tuned XGB | Sei - XGB [95% CI] | ChromBPNet - XGB [95% CI] |
|---|---|---|---|---|
| T cell | **0.878** | 0.741 | **+0.137** [+0.124, +0.150] | -0.021 [-0.034, -0.008] |
| K562 | **0.824** | 0.769 | **+0.055** [+0.044, +0.065] | -0.065 [-0.076, -0.053] |
| GM12878 | **0.846** | 0.755 | **+0.091** [+0.080, +0.101] | -0.066 [-0.077, -0.055] |

- **Sei is the first predictor in this benchmark to beat a tuned k-mer baseline at matched
  composition in all three biosamples** - by a wide margin (+0.055 to +0.137). The max-over-tracks
  score is slightly higher still (+0.086 to +0.144). This is the positive counterpart to
  AlphaGenome's evaluation (exp 40) and reframes the benchmark: the matched-set ceiling is
  substantially higher than tuned XGBoost, so earlier H0s (CIM, weak labels) were not limited by
  the task's information content.
- **R2 (gap <= 0.03) FAILS for every score, including tuned XGBoost itself** (Sei 0.037-0.052;
  XGB ~0.12-0.16): no score is composition-invariant in the full-vs-matched sense; the 0.03 bar
  is stricter than every existing method clears.
- ChromBPNet DNase-count scores are below tuned XGBoost everywhere and carry the highest
  composition decodability (0.80-0.88). A bias-corrected accessibility model does not transfer to
  this task under matched controls.

## Pins and caveats

- Sei weights: Zenodo record 4906997 (md5 verified in-job; CC-BY-4.0; code licence "academic and
  research use only" - compatible with our non-commercial use). Sei home is now
  `FunctionLab/sei-framework`; the model outputs 21,907 chromatin profiles (not the 1,000 the plan
  assumed); biosample-matched DNase track groups (45/58/8 tracks) were pinned with the group
  mean as the primary score (max reported). ChromBPNet: kundajelab MIT; ENCODE atlas models MIT;
  published DNase models exist for all three biosamples (naive CD8+ T cell ENCSR889ONK, K562
  ENCSR000EOT, GM12878 ENCSR000EMT; nobias h5, shas recorded) - no cell dropped.
- Context flanks (4096/2114 bp) fetched from the UCSC hg38 FASTA (sha256 recorded); hg38.fa.gz and
  the Sei tarball cached in `PxALabs/irg-ext-cache` (private).
- Pretraining overlap caveat: Sei and ChromBPNet trained on ENCODE data including the test
  chromosomes - same caveat class as run 37 / exp 40, inherited by every external-model result.

Compute: ~$0.8. Write-up: this file; run record `experiments/runs/20261224_irg-66-pretrained/`.
