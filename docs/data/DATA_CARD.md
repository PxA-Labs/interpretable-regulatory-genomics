# Data Card: ENCODE regulatory-element tables (T cell, K562, GM12878)

| Field | Value |
|-------|-------|
| Status | Active. Section 1 to 9 describe the current v2.1 tables; section 10 keeps the legacy v1 card text for traceability. |
| Version | 2.1 tables (card revised from the v1 card) |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | ENCODE SCREEN cCRE sequence tables used by notebooks 01-33 of this repository, and the supporting public Hugging Face repositories. Not a card for models. |

Purpose: document where the data come from, how the tables were built, what they can and cannot support, and how they are distributed.

The authoritative published copy and its machine-readable card are on Hugging Face: [PxALabs/encode-regulatory-elements](https://huggingface.co/datasets/PxALabs/encode-regulatory-elements). Run records are in [experiments/runs/](../../experiments/runs/) and indexed in [experiments/REGISTRY.md](../../experiments/REGISTRY.md).

## Contents

1. [Motivation](#1-motivation)
2. [Composition](#2-composition)
3. [Collection process](#3-collection-process)
4. [Preprocessing and labelling](#4-preprocessing-and-labelling)
5. [Uses and non-uses](#5-uses-and-non-uses)
6. [Distribution and licences](#6-distribution-and-licences)
7. [Maintenance](#7-maintenance)
8. [Known limitations](#8-known-limitations)
9. [Related public repositories](#9-related-public-repositories)
10. [Legacy v1 card (superseded)](#10-legacy-v1-card-superseded)

---

## 1. Motivation

The tables support one research question: how much of the performance of sequence classifiers on ENCODE candidate cis-regulatory elements (cCREs) comes from sequence composition (GC, CpG, repeat content) rather than regulatory sequence grammar. They were built for benchmarking interpretable classifiers under confound controls, not as a general-purpose regulatory-element resource. The project is described in [README.md](../../README.md).

The tables were rebuilt as v2.1 (notebooks [01](../../kaggle/kernels/01-data-curation/) and [02](../../kaggle/kernels/02-package-dataset/)) after the v1 tables named `k562_*` were found to contain T-cell elements (see section 10).

## 2. Composition

Each row is a 1,000 bp window on GRCh38 with a binary label. Positives are cCREs of the classes `PLS` (promoter-like), `pELS` (proximal enhancer-like) and `dELS` (distal enhancer-like). Negatives are genomic windows outside the biosample's cCREs, one per positive, drawn by one of three strategies.

### Biosamples

Identities were checked against ENCODE file metadata.

| Key | ENCODE file | Biosample |
|---|---|---|
| `tcell` | `ENCFF726XBE` | naive CD8+ alpha-beta T cell (CL:0000900) |
| `k562` | `ENCFF464BRU` | K562 (EFO:0002067) |
| `gm12878` | `ENCFF590IMH` | GM12878 (EFO:0002784) |

### Tables (v2.1)

Nine tables: three biosamples times three negative strategies. Counts are from the dataset card published with run 02 ([experiments/runs/20261119_irg-02-package-dataset/](../../experiments/runs/20261119_irg-02-package-dataset/irg_curated/README.md)).

| Table | Rows | Positives | Negatives | Dropped duplicates | Homology-flagged |
|---|---|---|---|---|---|
| tcell/gc_matched | 85,180 | 42,595 | 42,585 | 10 | 557 |
| tcell/random_unmatched | 85,189 | 42,595 | 42,594 | 1 | 527 |
| tcell/flanking | 85,189 | 42,595 | 42,594 | 1 | 102 |
| k562/gc_matched | 114,480 | 57,246 | 57,234 | 12 | 664 |
| k562/random_unmatched | 114,489 | 57,246 | 57,243 | 3 | 708 |
| k562/flanking | 114,490 | 57,246 | 57,244 | 2 | 125 |
| gm12878/gc_matched | 128,845 | 64,426 | 64,419 | 7 | 567 |
| gm12878/random_unmatched | 128,849 | 64,426 | 64,423 | 3 | 755 |
| gm12878/flanking | 128,848 | 64,426 | 64,422 | 4 | 123 |

`gc_matched` is the primary benchmark. Random negatives inflate scores and are not used as the headline ([registry](../../experiments/REGISTRY.md), run 03).

### Schema

Files are `<biosample>_<strategy>.parquet`, with strategy one of `gc_matched`, `random_unmatched`, `flanking`.

| Column | Meaning |
|---|---|
| `id`, `biosample`, `negative_strategy` | Row identifier and table keys |
| `chrom`, `start`, `end` | GRCh38 coordinates of the 1,000 bp window |
| `accession` | ENCODE cCRE accession (`EH38E...`); synthetic for negatives |
| `classification` | cCRE class or the negative-strategy tag |
| `sequence` | Uppercase DNA, length 1,000 |
| `gc` | GC fraction |
| `label_binary` | 1 regulatory element, 0 background |
| `label_3class` | 0 background, 1 PLS, 2 pELS or dELS (as stated on the published card) |
| `split` | `train`, `val` or `test` |
| `max_train_jaccard`, `homology_flag` | Maximum 8-mer Jaccard similarity to any training sequence; flag for validation or test rows at or above 0.3 |

Also published: `slm_ready/*.jsonl.gz` (GC-matched only), `splits.json`, `validation_report.json` and `MANIFEST.sha256`.

### Splits

By chromosome: train chr1-14, X, Y; validation chr15-18; test chr19-22 (`splits.json`). Splits are disjoint by chromosome. CONTRIBUTING.md lists the canonical training set as chr1-14 + chrX. <!-- TODO(verify): confirm with maintainers that chrY belongs to the training set; the executed split and splits.json include it. -->

## 3. Collection process

| Item | Source | Notes |
|---|---|---|
| Positive regions | ENCODE SCREEN registry cCRE annotations for three biosamples, GRCh38, from the ENCODE portal | Files in the table above. Classes `PLS`, `pELS`, `dELS`. |
| SCREEN registry version | Mixed across biosamples | T cell (ENCSR787LLJ) is labelled v4; K562 (ENCSR301FDP) and GM12878 (ENCSR820WFY) are labelled v2 in ENCODE portal metadata, checked 2026-12-03 ([manuscript methods](../manuscript/02_methods.md)). Re-deriving K562 and GM12878 from a v4 annotation was not done. |
| Reference genome | GRCh38 / hg38 | Not redistributed. On Kaggle, attach `aliabedimadiseh/grch38-human-genome-dna`. |
| Motif database | JASPAR 2024 CORE vertebrates non-redundant PFMs (879 motifs) | Used for the motif analyses (notebook 10). Mirrored as `PxALabs/irg-jaspar2024`. JASPAR states CC BY 4.0. |
| Repeat annotation | UCSC RepeatMasker (`rmsk`) track for hg38 | Used for repeat-matched test sets. Mirrored as `PxALabs/irg-repeat-coverage`. |

Because the registry version differs by biosample, absolute performance is not compared across biosamples as if the element sets were equivalent; model families are compared within each biosample ([manuscript methods](../manuscript/02_methods.md)).

CTCF-only and CTCF-bound classes are not included.

Provenance of the build: source snapshot git SHA `ac3e4156be59a868885099c707400ee107b0ce53`, seed 42, Kaggle kernel `irg-01-data-curation` version 4 ([run record](../../experiments/runs/20261118_irg-01-data-curation/run.yaml)).

## 4. Preprocessing and labelling

1. Resize each cCRE to a 1,000 bp window centred on the element.
2. Draw one negative window per positive outside the biosample's cCREs, by one strategy:
   - `gc_matched`: rejection sampling to the GC distribution of the positives (the earlier v1 tolerance was 5 %).
   - `random_unmatched`: uniform non-coding windows.
   - `flanking`: windows shifted by about 5 kb from the positive (v1 description: +/- 5 kb shift).
3. Three K562 `gc_matched` negatives (chr19: 1, chr20: 2) could not be matched within the sampler's time limit and were filled with random coordinates.
4. Verify input hashes (14 of 14 verified) and drop exact duplicate sequences (1-12 rows per table, all negatives) in run 02.
5. Assign chromosome splits and compute `max_train_jaccard` and `homology_flag`.
6. For evaluation, the repository builds GC+CpG-matched (8 x 8 bins) and GC+CpG+repeat-matched (6 x 6 x 6 bins) test subsets from these tables ([manuscript methods](../manuscript/02_methods.md)). These subsets are not stored in the tables.

<!-- TODO(verify): confirm that the v2.1 negative-sampling parameters (GC tolerance, flank shift) are unchanged from the v1 description kept in section 10; the curation notebook is kaggle/kernels/01-data-curation/. -->

## 5. Uses and non-uses

Intended uses:

- Benchmarking interpretable sequence classifiers of regulatory elements under composition and repeat confound controls.
- Studying shortcut features (GC, CpG, repeats) and their removal.
- Reproducing the experiments in [experiments/REGISTRY.md](../../experiments/REGISTRY.md).

Not intended:

- Clinical or variant-level interpretation.
- Claims about cell types other than the three biosamples above.
- Comparing absolute AUROC across biosamples (mixed registry versions).
- Use as ground truth for inactive DNA: negatives are not proven inactive.
- Training on test chromosomes or selecting models on them.

## 6. Distribution and licences

| Item | Terms |
|---|---|
| Project code and models | MIT ([LICENSE](../../LICENSE)) |
| Project's own tables, run records and result files | CC BY 4.0 as stated in [README.md](../../README.md) <!-- TODO(verify): the run-02 staged card uses `license: other`; confirm the licence field on the live Hugging Face card matches README.md. --> |
| ENCODE-derived content | ENCODE data-use policy: free use, citation requested (cite ENCODE and the file accessions). Stated on the Hugging Face dataset card for `PxALabs/encode-regulatory-elements`; see also the [ENCODE citation guidance](https://www.encodeproject.org/help/citing-encode/). |
| JASPAR | CC BY 4.0 per JASPAR; cite JASPAR |
| UCSC tracks (RepeatMasker, phyloP) | Credit UCSC; check UCSC terms for the annotation |
| `irg-repeat-coverage` | Licence `other`; RepeatMasker library terms unresolved |

The GRCh38 sequence is not redistributed. Each Hugging Face card states its own licence and limitations.

## 7. Maintenance

- Maintainers: project maintainers ([CODEOWNERS](../../.github/CODEOWNERS)). Report errors through GitHub Issues.
- Versioning: v1 (legacy, not used in cited results) and v2.1 (current). Table changes are recorded as run records ([registry](../../experiments/REGISTRY.md)) and integrity is checked with `MANIFEST.sha256`.
- Corrections to this card are recorded in the legacy section rather than deleted.
- No scheduled refresh against newer SCREEN releases is planned. <!-- TODO(verify): confirm with maintainers whether a v4 re-derivation of K562 and GM12878 is planned. -->

## 8. Known limitations

- Negatives are genomic regions outside the biosample's cCREs. They can still be regulatory in other cell types: 5-10% of negatives are cCREs of another biosample and score higher beyond composition ([wave 1 write-up](../results/wave1_uncertainty.md)).
- Labels come from the same marks used to define cCREs, so some analyses are partly circular ([CpG follow-up](../results/cpg_bio_followup.md)).
- SCREEN registry versions are mixed across biosamples (section 3).
- Homology flags use 8-mer Jaccard, a heuristic and not alignment-based homology. Chromosome hold-out does not remove paralogous or repeat-derived sequence shared across splits; see [clustered re-split](../results/clustered_resplit.md) and [cluster control](../results/cluster_control_w33.md).
- Three K562 GC-matched negatives use random coordinates after a sampler timeout.
- chrY has no K562 or GM12878 positives (published card).
- CTCF-only and CTCF-bound classes are absent.

## 9. Related public repositories

All are in the [PxALabs](https://huggingface.co/PxALabs) organisation on Hugging Face.

| Repository | Contents | Licence note |
|---|---|---|
| [PxALabs/encode-regulatory-elements](https://huggingface.co/datasets/PxALabs/encode-regulatory-elements) | The v2.1 tables and card | See section 6 |
| [PxALabs/irg-repeat-coverage](https://huggingface.co/datasets/PxALabs/irg-repeat-coverage) | RepeatMasker coverage per window | `other`; terms unresolved |
| [PxALabs/irg-jaspar2024](https://huggingface.co/datasets/PxALabs/irg-jaspar2024) | JASPAR 2024 CORE vertebrates non-redundant motifs (MEME) | CC BY 4.0 per JASPAR |
| [PxALabs/irg-conservation-phylop](https://huggingface.co/datasets/PxALabs/irg-conservation-phylop) | phyloP-derived values | See the card |
| [PxALabs/irg-cluster-assignments](https://huggingface.co/datasets/PxALabs/irg-cluster-assignments) | Homology-cluster assignments | See the card |
| [PxALabs/irg-experiment-runs](https://huggingface.co/datasets/PxALabs/irg-experiment-runs) | Run records | See the card |

---

## 10. Legacy v1 card (superseded)

> **Superseded.** This section is the v1 card, kept for history. The v1 tables were raw inputs that were never leakage-audited and are not used in any result cited by the [registry](../../experiments/REGISTRY.md). The current tables are described in sections 1 to 9.

Status at the time: **v1 (raw inputs, not yet leakage-audited).** See "Known issues" below before using for any claim.

### Provenance (v1)

| Item | Source | Notes |
|---|---|---|
| Positive regions | ENCODE SCREEN V4 biosample cCRE annotations, GRCh38 | `ENCFF726XBE` = **naive CD8+ alpha-beta T cell** (CL:0000900); `ENCFF464BRU` = K562; `ENCFF590IMH` = GM12878 (identities from ENCODE file metadata, checked 2026-11-18) |
| Reference genome | GRCh38 / hg38 | Not redistributed here. On Kaggle attach `aliabedimadiseh/grch38-human-genome-dna` |
| Motif database | JASPAR 2024 CORE vertebrates non-redundant PFMs (879 motifs) | CC BY 4.0. Correction: the v1 card said "JASPAR 2026"; the code, run record and Hugging Face copy say JASPAR 2024. |

v1 positives are `PLS` (promoter-like) and `dELS` (distal enhancer-like) elements, resized to a centred 1000 bp window.
`pELS` and CTCF-only classes are **not** in the v1 tables. The v2.1 tables add `pELS`.

The registry-version note for v1 ("SCREEN V4" for all three files) is superseded by section 3: the version is mixed across biosamples.

### Local layout (git-ignored, not tracked)

```text
data/
├── raw/                      # cCRE BEDs (K562, GM12878)
├── reference/                # chr22 FASTA (demo only)
├── processed/                # 200-row chr22 demo subsets (K562, GM12878)
├── phase_1_data/
│   ├── raw/  reference/      # registry BED, JASPAR PFMs
│   └── processed/            # FULL K562 tables, 3 negative strategies
└── phase_3_data/             # chr19-only subset (test-mode)
```

The paths above are hard-coded in `scripts/phase1_analysis/*.py` and `src/data/download.py`, so the local layout is intentionally unchanged.
The reproducible copy lives on Kaggle: `purvanshj009/encode-regulatory-switches-data`.

### Table schema (v1 `*_combined_*.tsv`)

| Column | Type | Meaning |
|---|---|---|
| `chrom`, `start`, `end` | str/int/int | GRCh38 coordinates (1000 bp window) |
| `accession` | str | ENCODE cCRE accession (`EH38E…`); synthetic for negatives |
| `classification` | str | `PLS`, `dELS`, or the negative-strategy tag |
| `sequence` | str | Uppercase DNA, length 1000 |
| `gc` | float | GC fraction |
| `label` | int | `1` active regulatory, `0` background (binary tables) |

### Row counts (v1, full `phase_1_data` tables, measured 2026-11-18)

> **Cell type warning:** these tables are named `k562_*` but their positives come from `ENCFF726XBE`, which ENCODE lists as
> *naive CD8+ alpha-beta T cell*. 26,362 of its 26,364 PLS+dELS elements are the positives; only 2,279 overlap the true K562 file `ENCFF464BRU`.
> Treat them as **T-cell** data until regenerated.
> <!-- TODO(verify): the run-01 validation report records a legacy K562 overlap of 2,489 (and 26,362 T cell, 2,730 GM12878); reconcile with the 2,279 recorded here. -->

| Table | Rows | Positives | Negatives | Negative strategy |
|---|---|---|---|---|
| `k562_combined_gc_matched.tsv` | 52,724 | 26,362 | 26,362 | GC-matched (5 % tolerance) |
| `k562_combined_random_unmatched.tsv` | 52,724 | 26,362 | 26,362 | uniform non-coding |
| `k562_combined_flanking.tsv` | 52,724 | 26,362 | 26,362 | +/- 5 kb shift |
| `phase_3_data/k562_combined_dataset.tsv` | 4,032 | 2,016 | 2,016 | chr19 only |

### Known issues (v1; tracked in the audit issue)

0. **Mislabelled cell type (critical).** The full "K562" tables are naive CD8+ T-cell cCREs (see warning above). Results in discussions #1, #5, #16 and the Phase 1/3 notebooks are therefore not K562 results.
1. **Count mismatch.** Discussion #16 reports 26,364 positives; the stored table has 26,362.
2. **Possibly two different protocols (unconfirmed).** The notebooks fall back to a chr19-only test mode, and `phase_3_data` is chr19-only.
   Headline numbers in discussions #1 and #5 may come from that mode, while #16 states full mode with chr19-22 as test.
   Until the re-run in the audit issue, treat them as not directly comparable.
3. **Logged split != executed split.** `src/tracking/logger.py` records train / val (chr15-18) / test (chr19-22);
   the notebooks train on everything except chr19-22 and have no validation fold.
4. **No homology filtering.** Chromosome hold-out does not remove paralogous or repeat-derived sequence shared
   across train and test (e.g. Alu / L1). Leakage is untested. (v2.1 adds the 8-mer Jaccard `homology_flag`; see section 8 for its limits.)
5. **Negatives are not proven inactive.** Non-cCRE regions can still be regulatory in other cell types.
6. **Multiclass and GM12878 tables** referenced in discussion #18 (2,558 / 3,414 sequences) are not in the repository.

### Intended use / non-use (v1)

Intended: benchmarking interpretable sequence classifiers of regulatory elements under confound controls.
Not intended: clinical or variant-level interpretation; claims about cell types other than K562 / GM12878.
