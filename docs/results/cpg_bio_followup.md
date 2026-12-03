# Does the CpG gradient track methylation, TF occupancy and motifs? (notebook 28, experiment W4.3)

Run `20261203_irg-28-cpg-bio-followup` (Kaggle v4, CPU only, 934 s, no GPU). Hypotheses and decision rules were written in the notebook header before any run (`kaggle/kernels/28-cpg-bio-followup/28_cpg_bio_followup.py`). Sources, accessions and the circularity statement are in `docs/data/w43_sources.md`. All numbers below are read from `experiments/runs/20261203_irg-28-cpg-bio-followup/results/`.

**Read this first: the design is circular.** PLS requires H3K4me3, which marks unmethylated CpG-rich sites (background knowledge, not verified here), and DNase openness is part of every cCRE label and also drives ChIP peak calling. So low methylation and high occupancy in cCREs follow largely from how the labels are built. Passing a test below shows consistency with "the CpG gradient tracks unmethylated, open, CpG-rich chromatin"; it cannot separate that from "the labels define it". SHAP explains the model, not the cell.

## Data actually used
- K562 WGBS ENCSR765JPC and GM12878 WGBS ENCSR890UQO (HAIB, GRCh38, gemBS calls, 2 replicates pooled): 104.3 M and 106.3 M CpG-call lines; median coverage per call 6.1 and 7.1 reads. 98.7% (K562) and 98.8% (GM12878) of windows had at least 10 reads and 3 calls. All md5 matched ENCODE.
- 30 TF ChIP-seq optimal-IDR peak files (16 TFs in K562, 14 in GM12878; GM12878 MYC and SP1 had no qualifying file). The header said "14-15"; the real counts are 16 and 14.
- Windows: 114,480 (K562) and 128,845 (GM12878) 1 kb windows of the v2.1 GC-matched tables (all classes and splits for descriptive tests; test chromosomes for models).

## H1: methylation parallels the gradient: precommitted rule met in both biosamples (weakly for the PLS vs dELS part in GM12878)
Methylation M (mean over windows), class minus background reweighted to the class's CpG-o/e x GC cells, 95% bootstrap interval:

| biosample | PLS | pELS | dELS | PLS minus dELS |
|:--|:--|:--|:--|:--|
| K562 | -0.343 [-0.353, -0.334] | -0.294 [-0.303, -0.286] | -0.094 [-0.099, -0.090] | -0.250 [-0.260, -0.240] |
| GM12878 | -0.347 [-0.356, -0.338] | -0.389 [-0.397, -0.381] | -0.263 [-0.266, -0.259] | -0.085 [-0.094, -0.075] |

Raw class means of M: K562 PLS 0.050, pELS 0.090, dELS 0.217, background 0.348; GM12878 PLS 0.064, pELS 0.111, dELS 0.257, background 0.523.
- Amendment note (2026-12-03, after audit): the precommitted rule (PLS gap <= -0.15 and PLS minus dELS < 0, intervals excluding 0) is met literally in both biosamples, but the PLS minus dELS margin in GM12878 is small (-0.085) and PLS vs pELS reverses sign between biosamples. "Passed" means the rule was met, not that PLS > pELS > dELS depletion was shown. The statement that H3K4me3 marks unmethylated CpG-rich sites is background knowledge, not verified here and not cited.
- The gradient is PLS ~ pELS, then dELS. PLS is not more depleted than pELS (difference -0.050 in K562, +0.042 in GM12878), which parallels notebook 12's finding that pELS is as separable as PLS once composition is matched.
- Even in the top CpG-o/e decile, background windows are not unmethylated (mean M 0.42 in K562, 0.27 in GM12878) while PLS is 0.03. So CpG density alone does not predict an unmethylated state in these windows; the cCRE state does. This is the expected consequence of the label definition and is not independent mechanistic evidence.
- The K562 background is much less methylated than GM12878's (0.35 vs 0.52); I did not investigate why (K562 is a cancer line; that explanation is unverified), and it means the gaps are not comparable across biosamples in magnitude.

## H2: methylation adds to composition: rule passed (PLS and dELS, both biosamples)
Matched test windows, XGBoost, 3 seeds, AUROC of [GC, CpG o/e] versus plus M:

| biosample | class | base | plus M | gain [95% CI] |
|:--|:--|--:|--:|:--|
| K562 | PLS | 0.542 | 0.858 | 0.315 [0.297, 0.333] |
| K562 | pELS | 0.531 | 0.832 | 0.301 [0.286, 0.315] |
| K562 | dELS | 0.535 | 0.774 | 0.239 [0.222, 0.254] |
| GM12878 | PLS | 0.569 | 0.902 | 0.333 [0.312, 0.356] |
| GM12878 | pELS | 0.534 | 0.897 | 0.364 [0.348, 0.378] |
| GM12878 | dELS | 0.526 | 0.809 | 0.283 [0.268, 0.296] |

These gains are large, but methylation is measured in the same cells in which the cCRE labels were defined from open-chromatin and histone data, so this shows M encodes the label, not that it explains what sequence models learn. The sequence models of notebooks 07 to 15 are not compared here.

## H3: TF occupancy follows the gradient: rule NOT met
Only 0 of 16 TFs (K562) and 1 of 14 (GM12878, NFYA) had R_PLS >= R_pELS >= R_dELS (needed: at least 2/3 in both). Instead, for most TFs the occupancy ratio against matched background is largest in dELS (for example K562 TAF1: PLS 26.0, pELS 32.6, dELS 83.9; GM12878 EP300: 22.9, 32.2, 260.8; full table in `tf_occupancy_ratios.csv`). All TFs in all classes except K562 ZBTB33 in PLS (0.75) and pELS (0.87) have ratios above 1; the dELS ratio's interval is above 1 for all 16 and 14 TFs.
Cautions: matched-background occupancy is very low for many TFs (raw background overlap 0.000 to 0.09), which inflates and destabilises ratios; ratios mostly reflect open chromatin, which every cCRE class has and the background does not; matching is on CpG and GC, and dELS windows sit in different (less CpG-rich) cells than PLS windows, so the ratios are not on one scale across classes. Different labs and antibodies mean TF-to-TF comparisons are not meaningful. So: occupancy does not reproduce a PLS > pELS > dELS gradient; it does not argue against the methylation result either.

## H4: JASPAR motif add-ins for dELS: rule passed (both biosamples)
13 of the 16 TFs have an exact-name JASPAR 2024 matrix (none for EP300, POLR2A, TAF1; the 13 are listed in `motifs_used.csv`). dELS versus background, matched test windows, AUROC gain over [GC, CpG o/e] (base 0.531 K562, 0.523 GM12878):

| biosample | real motifs gain [CI] | mean of 2 position-permuted controls | real minus control [CI] |
|:--|:--|--:|:--|
| K562 | 0.086 [0.075, 0.099] | 0.047 | 0.040 [0.029, 0.051] |
| GM12878 | 0.086 [0.075, 0.097] | 0.030 | 0.056 [0.045, 0.066] |

So about 55% of K562's gain and about 35% of GM12878's is also produced by permuted matrices, which retain base composition: max-score features carry sequence-composition information that [GC, CpG o/e] misses. The motif-specific part is the 0.04 to 0.06 difference. PLS: gain over base 0.136 (K562), 0.104 (GM12878), real minus control 0.066 and 0.061; pELS: 0.089 and 0.082, real minus control 0.016 and 0.018. Only two control sets were used, intervals resample test windows only, and motif scores are also confounded with open chromatin, so "motif-specific" should be read as "beyond permuted matrices", not as validated binding.

## What this does and does not support
- Supports: windows in all three cCRE classes are much less methylated than CpG-matched background in both cell lines, and dELS less so than PLS/pELS; this is consistent with the notebook-12 CpG gradient, with the circularity caveat above.
- Does not support: a TF-occupancy gradient; any claim that the CpG gradient is regulatory mechanism rather than label definition; any claim about T cells (no verified T-cell WGBS was used).
- Not done: methylation within matched non-cCRE open chromatin (a control that would partly break the circularity: it needs a DNase-open, non-cCRE window set that I did not build); per-window attribution from the saved CNNs; multiple-testing correction across the 30 TFs.

## Limitations
Fixed untuned XGBoost; bootstrap intervals resample windows and do not carry training-seed or matching variance; 1 kb windows versus 200 to 600 bp peaks; WGBS coverage differs by GC; TF selection (16) was mine; windows within a class are not independent (neighbouring cCREs), so intervals are probably too narrow.
