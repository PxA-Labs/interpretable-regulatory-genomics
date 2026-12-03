# W4.3 verified data sources (notebook 28)

Verified on 2026-12-03 through the ENCODE REST API (`https://www.encodeproject.org/experiments/<accession>/?format=json` and `/search/`), not from search snippets. All files are `released` and GRCh38. Nothing here was downloaded locally except a 3 MB head of one WGBS file and one 33,686-line peak file, to check the column layout; the full files are fetched inside the Kaggle kernel.

## Whole-genome bisulfite sequencing (WGBS)

Both accessions seen earlier only in snippets are real and are what they were guessed to be.

| accession | assay | biosample (ENCODE `biosample_ontology.term_name`) | lab | replicates |
|:--|:--|:--|:--|:--|
| ENCSR765JPC | Whole Genome Bisulfite Sequencing (WGBS) | K562 (cell line) | Richard Myers, HAIB | 2 biological, 1 technical each |
| ENCSR890UQO | Whole Genome Bisulfite Sequencing (WGBS) | GM12878 (cell line) | Richard Myers, HAIB | 2 biological, 1 technical each |

Each experiment has two processings of the CpG calls on GRCh38. Notebook 28 uses the newer one (gemBS, files made 2021-07-17, `bed9+`, flagged `preferred_default` for replicate 1); the 2016 `bedMethyl` files (dme-extract) are not used.

| biosample | replicate | file | bytes | md5 (ENCODE API) |
|:--|:--|:--|--:|:--|
| K562 | 1 | ENCFF660IHA | 589,153,143 | b942bcb20f7c8f969f57d5f6c4ea8ac3 |
| K562 | 2 | ENCFF328NMN | 613,045,280 | 4675320ae32ea166ad4de06b37220542 |
| GM12878 | 1 | ENCFF570TIL | 647,109,046 | 024581714bc2289e08faedd2e335f3e8 |
| GM12878 | 2 | ENCFF614QHA | 642,351,692 | c21abade0e713685807dadd863f9e49f |

Column layout, read from the first lines of ENCFF660IHA: tab-separated, no header, chrom, start (0-based), end, quoted name, score, strand, thickStart, thickEnd, colour, **column 10 = read coverage, column 11 = percent methylated (0-100)**, then sequence context (`CG`). Strands are separate lines. I infer columns 10 and 11 from the data (small integers; 0-100) and the bedMethyl convention; the first lines show coverage 1 to 3 and percent 100 or 0 only. The notebook asserts that column 11 lies in [0, 100] and reports the coverage distribution before using it.

## TF ChIP-seq (found by search, none were known)

Query: `type=Experiment, assay_title=TF ChIP-seq, biosample term_name in {K562, GM12878}, status=released, assembly=GRCh38`. Totals returned: 771 K562 and 188 GM12878 experiments; 120 TF targets occur in both.

Selection rule, fixed before any analysis: TFs from a short list chosen for relevance to CpG-rich promoters and enhancers (CTCF, MYC, MAX, SP1, NRF1, YY1, GABPA, USF1, ELF1, E2F4, TAF1, POLR2A, EP300, ZBTB33, NFYA, REST); per biosample and TF, the experiment with the lowest accession that is not perturbed and has an `optimal IDR thresholded peaks` bed narrowPeak file on GRCh38 from both replicates. md5 of ENCFF948CPI recomputed locally after download matches the API value.

Not available under that rule: GM12878 MYC (only conservative / replicate-level IDR files), GM12878 SP1 (only a replicate-2 IDR file). They are left out, not replaced.

The 16-TF list is my choice, not a claim that these are the most informative TFs, and the TF experiments come from different labs and antibodies, so occupancy rates are not comparable across TFs.

| biosample | TF | experiment | file | file type | replicates | bytes | md5 (ENCODE API) | lab |
|:--|:--|:--|:--|:--|:--|--:|:--|:--|
| GM12878 | CTCF | ENCSR000AKB | ENCFF356LIU | optimal IDR thresholded peaks | [1, 2] | 666,122 | bec0a5b3954eadf15bf0e901b863b037 | Bradley Bernstein, Broad |
| GM12878 | E2F4 | ENCSR000DYY | ENCFF687SFB | optimal IDR thresholded peaks | [1, 2] | 83,076 | 563c0d5cee7b626c61508bddca8d0fa4 | Michael Snyder, Stanford |
| GM12878 | ELF1 | ENCSR841NDX | ENCFF948CPI | optimal IDR thresholded peaks | [1, 2] | 621,012 | 4c3b138d189d14558311eafc7bdc5880 | Michael Snyder, Stanford |
| GM12878 | EP300 | ENCSR000BHB | ENCFF510FUM | optimal IDR thresholded peaks | [1, 2] | 87,078 | e5671af475cef3c62bdaba84b37c57e1 | Richard Myers, HAIB |
| GM12878 | GABPA | ENCSR331HPA | ENCFF946ACA | optimal IDR thresholded peaks | [1, 2] | 153,113 | 3eb48d3f5e84af61257eedd43cb78961 | Richard Myers, HAIB |
| GM12878 | MAX | ENCSR000DZF | ENCFF270NAL | optimal IDR thresholded peaks | [1, 2] | 348,024 | 7c7213a90e1e95819536c530e0fa54b8 | Michael Snyder, Stanford |
| GM12878 | NFYA | ENCSR000DNN | ENCFF278GJK | optimal IDR thresholded peaks | [1, 2] | 21,860 | 6ff434803bec3ea663a04dcdb5e91a2c | Kevin Struhl, HMS |
| GM12878 | NRF1 | ENCSR000DZO | ENCFF652BRY | optimal IDR thresholded peaks | [1, 2] | 89,258 | 074167810e21167ebe5514044b7a9555 | Michael Snyder, Stanford |
| GM12878 | POLR2A | ENCSR000BGD | ENCFF455ZLJ | optimal IDR thresholded peaks | [1, 2] | 889,824 | 09d7e00ece3d0d68c1485b38d2c7fe64 | Richard Myers, HAIB |
| GM12878 | REST | ENCSR000BGF | ENCFF274BBE | optimal IDR thresholded peaks | [1, 2] | 109,254 | fa6628790c3f493dcfca9008a5581857 | Richard Myers, HAIB |
| GM12878 | TAF1 | ENCSR000BGS | ENCFF540AAP | optimal IDR thresholded peaks | [1, 2] | 296,703 | b57a74e5aefde946a17deafa312166e5 | Richard Myers, HAIB |
| GM12878 | USF1 | ENCSR000BGI | ENCFF701QXK | optimal IDR thresholded peaks | [1, 2] | 141,860 | 240ff17a5ab330385ccb93838dbe7fc6 | Richard Myers, HAIB |
| GM12878 | YY1 | ENCSR000BNP | ENCFF223MUF | optimal IDR thresholded peaks | [1, 2] | 595,214 | e0c1a03030d40720438ac80e3b88653f | Richard Myers, HAIB |
| GM12878 | ZBTB33 | ENCSR000BHC | ENCFF773OQL | optimal IDR thresholded peaks | [1, 2] | 49,529 | 4d7c3c256c2860a663dfe7f237fd63f8 | Richard Myers, HAIB |
| K562 | CTCF | ENCSR000AKO | ENCFF519CXF | optimal IDR thresholded peaks | [1, 2] | 873,695 | 7828af6ccfcb579226ce54757b98f05b | Bradley Bernstein, Broad |
| K562 | E2F4 | ENCSR000EWL | ENCFF225TLP | optimal IDR thresholded peaks | [1, 2] | 172,432 | bdda78cf9f5c0857af42c0c6077cd1c1 | Peggy Farnham, USC |
| K562 | ELF1 | ENCSR000BMD | ENCFF463GCH | optimal IDR thresholded peaks | [1, 2] | 569,548 | 425ae520c266a3da61db4b1767c41189 | Richard Myers, HAIB |
| K562 | EP300 | ENCSR000EGE | ENCFF755HCK | optimal IDR thresholded peaks | [1, 2] | 507,309 | 0f3d11026ed80414d813c56b0c574482 | Michael Snyder, Stanford |
| K562 | GABPA | ENCSR000BLO | ENCFF124HAC | optimal IDR thresholded peaks | [1, 2] | 261,370 | 02eada5e9e0de75b0ff67b7d443fead1 | Richard Myers, HAIB |
| K562 | MAX | ENCSR000BLP | ENCFF900NVQ | optimal IDR thresholded peaks | [1, 2] | 999,894 | 601ed3798660585b840d49abb2d4cb1c | Richard Myers, HAIB |
| K562 | MYC | ENCSR000EGJ | ENCFF492XUU | optimal IDR thresholded peaks | [1, 2] | 530,950 | de1e6fbb2410c41327714236770bd01e | Michael Snyder, Stanford |
| K562 | NFYA | ENCSR000EGR | ENCFF302CPE | optimal IDR thresholded peaks | [1, 2] | 79,562 | 7edd9048d520370449e8277c99d9e666 | Michael Snyder, Stanford |
| K562 | NRF1 | ENCSR494TDU | ENCFF543STN | optimal IDR thresholded peaks | [1, 2] | 617,859 | a0c264cf57e6f232c64edeacf60a911a | Michael Snyder, Stanford |
| K562 | POLR2A | ENCSR000BMR | ENCFF182YZG | optimal IDR thresholded peaks | [1, 2] | 664,881 | b944c338bd7ff9253c3498707b9b6b12 | Richard Myers, HAIB |
| K562 | REST | ENCSR000BMW | ENCFF023ZUW | optimal IDR thresholded peaks | [1, 2] | 236,250 | 32adbc5e9e50c18860ffbb3c15be97b6 | Richard Myers, HAIB |
| K562 | SP1 | ENCSR991ELG | ENCFF452LDK | optimal IDR thresholded peaks | [1, 2] | 269,540 | c9f1fe671a19405e9d00c16311861993 | Michael Snyder, Stanford |
| K562 | TAF1 | ENCSR000BKS | ENCFF453TIB | optimal IDR thresholded peaks | [1, 2] | 320,021 | fb8f377ae4ee66faf20bbc08f92960dc | Richard Myers, HAIB |
| K562 | USF1 | ENCSR000BKT | ENCFF717KGR | optimal IDR thresholded peaks | [1, 2] | 344,249 | 265cbc2d514f989af73979fec5570bb3 | Richard Myers, HAIB |
| K562 | YY1 | ENCSR000BKU | ENCFF953BTB | optimal IDR thresholded peaks | [1, 2] | 274,304 | 5e0d8c3af8f5ee9de64681feb5dc4bfe | Richard Myers, HAIB |
| K562 | ZBTB33 | ENCSR876GXA | ENCFF556STK | optimal IDR thresholded peaks | [3, 4] | 1,123,859 | fbe90617a2d058c5b6c374a662588443 | Michael Snyder, Stanford |

## Motifs

`purvanshj009/irg-jaspar2024` (JASPAR 2024 CORE vertebrates non-redundant, MEME format), already in the project. Which of the TFs above have a matrix by exact name is determined and logged inside the notebook; not assumed here.

## Not verified / not used

- No T-cell WGBS or ChIP-seq was looked up: the T-cell biosample is naive CD8+ T cells and notebook 28 covers K562 and GM12878 only.
- Kaggle kernel access to encodeproject.org is not yet verified at the time of writing this file; the smoke run (kernel version 1) tests it. If it fails, this track stops as blocked.

## Circularity (read before interpreting any result)

- cCRE classes come from ENCODE's registry rules: promoter-like (PLS) requires a DNase-hypersensitive site, proximity to a TSS and a high H3K4me3 signal; enhancer-like classes use DNase plus H3K27ac. Citation for the rules: ENCODE Consortium (Moore et al. 2020, Nature 583:699); I have not re-read the rule text in this session.
- H3K4me3 is deposited at unmethylated, CpG-rich sites (background knowledge, not verified in this session). So a CpG signal in PLS can come from the label definition alone, and low CpG methylation at PLS windows is expected from the definition, not independent evidence of regulatory grammar.
- WGBS methylation and TF occupancy are measured in the same cells but are not independent of the labels: open chromatin (DNase) is part of the label and also drives ChIP-seq peak calling and reduces methylation.
- Consequences for the write-up: a result consistent with "the CpG gradient tracks unmethylated CpG-rich chromatin" does not distinguish "label definition" from "biology". Only a result against that reading (for example, matched-CpG background windows being just as unmethylated) would be informative against it.
