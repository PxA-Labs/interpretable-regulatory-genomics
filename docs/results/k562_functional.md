# Does the K562 model score track functional readouts beyond composition and DNase? (notebook 24, experiment W3.1)

Run `20261203_irg-24-k562-functional` (Kaggle v2, CPU only, 584 s, no GPU used). **K562 only; nothing here applies to GM12878, T cells or any other cell type.** Sources and access checks: `docs/data/w31_sources.md`. Hypotheses and decision rule were written into the notebook header before the run (one amendment, below). Models: saved K562 ShallowCNN, AttnCNN (notebook 07) and wide 6-mer XGBoost (notebook 11), seeds 0-2, seed-averaged probability, no retraining. Only chr19-22 (the held-out test chromosomes) are used, so the models have not seen these sequences. Each scoring window is 1,000 bp centred on the region midpoint.

Amendment made after the smoke run and before the full run: the ENCODE cCRE file ENCFF464BRU turned out to be the whole registry (926,535 rows) with K562-specific class labels, so "K562 cCRE" is defined as class containing PLS, pELS or dELS (primary; 67,975 rows); sensitivity: any class except Low-DNase (96,385 rows). The smoke run (v1, 800 windows) is not a result.

## A. STARR-seq activity (ENCODE ENCSR312UQM, file ENCFF253GJJ), 10,243 held-out windows

Partial Spearman of model score with activity, conditioning on GC and CpG o/e (G_C) and additionally on K562 DNase signal of the window (G_CD; ranks plus squares). 95% CI from a block bootstrap over 1 Mb blocks, 1,000 draws. Rule: H1 if G_CD is above 0.05 and its lower bound above 0.

| predictor | G_C [95% CI] | G_CD [95% CI] | rule |
|:--|--:|--:|:--|
| xgb_wide | 0.289 [0.264, 0.314] | 0.135 [0.115, 0.157] | H1 (conditional on column semantics) |
| shallow_cnn | 0.278 [0.252, 0.303] | 0.116 [0.094, 0.139] | H1 (conditional on column semantics) |
| attn_cnn | 0.220 [0.189, 0.252] | 0.046 [0.026, 0.070] | not H1 (estimate below 0.05) |
| DNase alone (G_C) | 0.393 [0.351, 0.437] | n/a | baseline |

The same pattern holds when activity is log2(output/input) instead of the first value column (G_CD 0.132, 0.108, 0.045). Raw Spearman with activity: xgb_wide 0.271, shallow_cnn 0.249, attn_cnn 0.224, DNase 0.310, GC -0.289, CpG o/e -0.048.

Reading (conditional on the first value column of ENCFF253GJJ being an activity measure, which is unconfirmed; see caveats): for two of three model families the score carries rank information about STARR activity that GC, CpG and DNase do not capture, with the pre-set size and interval. DNase alone is a stronger predictor of activity than any model. The AttnCNN gain is small and below the target. This is a statement about rank association within a selected set of windows, not evidence that the model uses regulatory mechanism.

## B. CRISPRi hits among tested elements overlapping a K562 cCRE (primary: PLS, pELS or dELS)

1,292 element-gene pairs, 52 hits (Regulated = significant and negative effect), 258 elements; prevalence 0.040. AUPRC with a 95% cluster bootstrap over elements (1,000 draws).

| predictor | AUPRC [95% CI] |
|:--|--:|
| xgb_wide | 0.036 [0.026, 0.056] |
| shallow_cnn | 0.036 [0.026, 0.051] |
| attn_cnn | 0.033 [0.025, 0.045] |
| minus distance to TSS | 0.508 [0.373, 0.653] |
| DHS.RPM (benchmark column) | 0.055 [0.038, 0.102] |
| DNase of the window (bigWig) | 0.058 [0.039, 0.107] |
| GC / CpG o/e | 0.043 / 0.035 |

Model AUPRC minus the better of the two baselines (distance, DHS.RPM): -0.472 [-0.618, -0.338], -0.472 [-0.617, -0.339], -0.476 [-0.623, -0.344]. **Outcome: H0 for all three families.** The sensitivity set (2,132 pairs, 57 hits, 399 elements, prevalence 0.027) gives the same ranking (model AUPRC 0.026-0.030; distance 0.434).

Reading: among elements that are already cCRE-like, the model score does not separate CRISPRi hits from non-hits (AUPRC about the prevalence). Distance to the TSS is by far the most informative of the predictors tried; DHS signal is also near the prevalence. We did not investigate why distance dominates (for example, how hits are distributed across the three source datasets); with 52 positives the intervals are wide.

## Caveats

- **Circularity.** cCREs are defined from DNase and histone marks, the STARR and CRISPR libraries were chosen using the same marks, and the models were trained on cCRE labels. Agreement with these readouts is therefore partly built in. This is why DNase is always conditioned on or compared against. The 1 kb DNase window mean and rank-plus-squares adjustment may leave residual confounding.
- **Plasmid STARR-seq GC bias.** GC and CpG are adjusted for, but only linearly and quadratically on ranks. GC alone has raw Spearman -0.29 with activity.
- **STARR table.** ENCFF253GJJ lists windows called significant, in both directions, with variable width (49-1,024 bp); activity is observed only for called windows, so correlations are range-restricted. Column meaning is not documented in the file metadata; the first value column correlates 0.913 with log2(output/input) computed from the next two columns, but their medians do not reproduce the first column's median (0.48 vs 0.515 input, 0.088 output). Treat A as conditional on that column being an activity measure. Two other Reddy-lab tables (ENCFF064NPV, ENCFF908UFR) were not used because their "log2FoldChange" column reaches about 3,400.
- **Window sampling.** Three STARR rows were dropped (10,246 held-out rows, 10,243 windows scored, from the log) and none of the CRISPR elements (487 held-out elements, 487 windows, from the log). The 5% N-base threshold is the notebook's filter; the log does not print the reason for the 3 dropped rows. No repeat fraction was available for the new windows, so matching used GC and CpG only (the original request mentioned repeats).
- **CRISPR benchmark.** Three source studies with different designs and power; no per-dataset adjustment; hits are the benchmark's `Regulated` flag. Only four chromosomes were scoreable without leakage, hence 52 positives.
- **Single run.** Three model seeds averaged, one bootstrap seed, one STARR experiment from one lab.
