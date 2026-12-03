# W3.1 data sources (K562 functional labels), access check of 2026-12-03

Every row below was actually opened (API call or file download) on 2026-12-03 from a local shell; only small files (up to 2.8 MB) were fetched locally, to read headers and counts. Nothing is committed here except this table. The notebook (`kaggle/kernels/24-k562-functional`) re-downloads what it needs inside Kaggle.

## CRISPRi element-gene benchmark (K562)

| Item | Exact location | What was opened | Result |
|---|---|---|---|
| Benchmark repo | `https://github.com/EngreitzLab/CRISPR_comparison` (GitHub API `/contents`) | directory listing, README, LICENSE | exists, MIT licence ("Copyright (c) 2025 Andreas R. Gschwind") |
| Data file | `resources/crispr_data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz`, raw URL `https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/main/resources/crispr_data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz` | full download (996,546 bytes), parsed | 10,356 element-gene pairs, all `CellType=K562`, all `ValidConnection=TRUE`; `Regulated` TRUE 471 / FALSE 9,885 (matches the repo README); datasets Gasperini2019 5,299, Nasser2021 3,751, Schraivogel2020 1,306; 3,941 distinct element coordinates, 419 with at least one `Regulated=TRUE` pair |
| Column dictionary | `resources/crispr_data/README.md` | read | defines `Regulated` (significant and negative effect), `distanceToTSS` (element centre to TSS), `DHS.RPM`, `DHS.percentile`, `H3K27ac.*`, etc. |
| Held-out chromosomes (our split, chr19-22) | derived from the file above | counted | 487 distinct elements (54 with a hit); 2,517 pairs (62 `Regulated=TRUE`) |
| `ENCODE_CRISPR_data` | named in the task as an EngreitzLab repo | GitHub API `/repos/EngreitzLab/ENCODE_CRISPR_data/contents` returned **404** | not under EngreitzLab. A repository of that name exists at `https://github.com/argschwind/ENCODE_CRISPR_data` (found by GitHub search; tree listing opened: it holds the pipeline scripts that build the benchmark, not a data table). Not used: the benchmark file above is the data. |

Genome build: the file name says GRCh38; element coordinates and the `name` column differ (the `name` column carries the source-study coordinates, e.g. hg19), so only `chrom/chromStart/chromEnd` are used.

## ENCODE K562 STARR-seq

ENCODE search `type=FunctionalCharacterizationExperiment&assay_title=STARR-seq&biosample_ontology.term_name=K562` returned **8 experiments**. (A search with `type=Experiment` returns none: STARR-seq lives under `FunctionalCharacterizationExperiment`.)

| Experiment | Lab | Status | Element-level file (GRCh38 unless stated) |
|---|---|---|---|
| ENCSR312UQM | Tim Reddy, Duke | released | ENCFF253GJJ (bed, "element quantifications", 87,667 rows, 2,345,200 bytes) |
| ENCSR926NDZ | Tim Reddy, Duke | released | ENCFF064NPV (60,732 rows) |
| ENCSR661FOW | Tim Reddy, Duke | released | ENCFF908UFR (38,671 rows) |
| ENCSR858MPS | Kevin White, UChicago | released | peak files only (ENCFF717VJK, ENCFF394DBM, ENCFF045TVA) |
| ENCSR514FNW, ENCSR729EGU | Haiyuan Yu, Cornell | released | csv quantification and hg19 regulatory-element beds (selected fragments) |
| ENCSR585AGE | Haiyuan Yu, Cornell | released | csv quantification (single and concatenated fragments) |
| ENCSR806PQN | Tim Reddy, Duke | archived | ENCFF806RQJ (not used: archived) |

Chosen for the notebook: **ENCSR312UQM / ENCFF253GJJ** (released, GRCh38, 4 biological replicates per the builder's reading of the ENCODE page, not re-checked in the audit, whole-genome tiled library; the largest element table). URL: `https://www.encodeproject.org/files/ENCFF253GJJ/@@download/ENCFF253GJJ.bed.gz`. The bigBed version (ENCFF211ARS) carries the autoSql `mpra_starr` ("BED6+5 MPRA/STARR-seq common file format"): `log2FoldChange, inputCount, outputCount, minusLog10PValue, minusLog10QValue`. Held-out chromosomes chr19-22 hold 10,246 rows.

**Problems found and stated up front (they limit what the analysis can claim):**

1. The rows are windows called significant by the pipeline (`minusLog10QValue` is at least 3.0 for every row of ENCFF253GJJ and at least 1.7 for every row of the other two Reddy files). Activity is therefore observed only for called windows, in both directions (log2 fold change from about -12 to +5.6), not for a random or all-cCRE sample. Correlations are on a selected, range-restricted subset.
2. The column values do not fully match the autoSql labels. In ENCFF064NPV and ENCFF908UFR the "log2FoldChange" column runs to about 3,400 (cannot be a log2 ratio; these look like signal differences), so those two files are **not used**. In ENCFF253GJJ the first column looks like a log2 ratio, but the median of the two "count" columns (0.376, 0.086) did not reproduce the median of that column in the builder's pre-run exploration, so the semantics are unconfirmed. Those pre-run medians (0.8 for the first column, 0.376 and 0.086 for the count columns) were reported by the builder and are not in committed outputs; they may come from a different subset than the held-out rows. The committed run (kernel v2, held-out chr19-22, 10,246 rows) gives 0.4845 (first column), 0.5145 (input column) and 0.088 (output column); see experiments/runs/20261203_irg-24-k562-functional/results/summary.json. Use the committed values. The notebook computes the rank correlation between the first column and log2(outputCount/inputCount) and prints it; the write-up reports it and treats the result as conditional on the first column being an activity measure. No documentation of the processing step was found in the file metadata.
3. Window lengths vary (49 to 1,024 bp); we score the 1,000 bp window centred on the region midpoint.

## Supporting inputs

| Item | Location | Opened |
|---|---|---|
| K562 cCRE registry | ENCODE `ENCFF464BRU` (GRCh38, "candidate Cis-Regulatory Elements", dataset `/annotations/ENCSR301FDP/`, 13,095,146 bytes), already named in `docs/data/DATA_CARD.md` | metadata read via API; file is read inside the kernel |
| K562 DNase-seq signal | ENCODE experiment ENCSR000EOT (DNase-seq, K562, UW), bigWig "read-depth normalized signal" GRCh38: ENCFF413AHU (rep 1, 741,715,358 bytes), ENCFF936BDN (rep 2, 532,211,194 bytes) | metadata read via API; the files (large) are fetched only inside Kaggle |
| GRCh38 sequence | Kaggle dataset `aliabedimadiseh/grch38-human-genome-dna` (used by notebook 01) | listing seen with the Kaggle CLI |
| Saved K562 models | outputs of kernels irg-07-cnn-tuned (`k562_shallow_cnn_s*.pt`, `k562_attn_cnn_s*.pt`) and irg-11-xgb-wide (`k562_xgb_k6_wide_s*.ubj`), as read by notebooks 13 and 15 | referenced as in notebook 13 |

Not checked: that the ENCODE K562 cCRE file ENCFF464BRU matches the cCRE set our K562 training positives were built from (the DATA_CARD records a cell-type mix-up for older tables; notebook 02 packages the corrected ones). Browser check for the user, if wanted: open `https://www.encodeproject.org/functional-characterization-experiments/ENCSR312UQM/` and confirm the processing description of the "element quantifications" file ENCFF253GJJ (what its first value column is).
