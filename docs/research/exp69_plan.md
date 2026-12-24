# AlphaGenome invariance under context scaling (2 kb / 4 kb) — precommitted plan (experiment 69)

Status: **research plan, nothing has been run.** Written 2026-12-24, in the style of
`docs/research/alphagenome_baseline_plan.md`. Decision rules below are fixed before the first
full run (a smoke run may precede this plan's merge, per house rules).

## 1. Question and why it is ours to ask

Experiment 40 scored AlphaGenome on the benchmark's 1 kb windows and found it is the only score
that passes the repo's invariance bar: full-minus-matched AUROC gaps 0.024 / 0.015 / 0.007 across
the three biosamples (<= 0.03 in all three), while every trained-from-scratch model leans on
composition (exp 39/42 gaps ~0.13-0.15; exp 61's 2 kb models gap 0.14-0.15). But exp 40 only
scored the 1 kb windows. Exp 61 showed the trained models' composition reliance persists at
2 kb/4 kb. Does AlphaGenome's matched-composition invariance survive the same context scaling,
or is it a 1 kb-window artefact? This is the natural replication of the exp 40 invariance claim
at the lengths where the rest of the benchmark fails it.

## 2. Design

- **Data:** the test-split windows of tcell, k562, gm12878 from `/input/win/{bio}_gc_matched.parquet`
  (the same windows scored by exp 40 and extracted by exp 61). No training; inference only.
- **Windows:** 2 kb and 4 kb sequences around the SAME element centres `c0 = (start+end)//2`,
  extracted from the pinned hg38 chromFa tarball
  `https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chromFa.tar.gz`
  (983,726,049 bytes, sha256 `2260cc9513b5194156fe7066bf9bac7d2ee598ab391b0651ad511bfe9d720a11`,
  as recorded by exp 61's jobs and re-computed on this run's downloads),
  exactly as exp 61's `hf_jobs/61-longcontext/run.py`: centre-extension, per-length drop if the
  interval leaves the chromosome or > 5% of bases are N (<= 100 of 2000; <= 200 of 4000), and the
  mid-match check that the 1 kb core of every extracted window equals the parquet sequence,
  asserted at rate 1.0 (exp 61 observed 1.0 on all rows, smoke and full).
- **Subsample (API budget):** PER (biosample, length), 1000 positives + 1000 negatives drawn from
  the scored-eligible (surviving extraction at that length) test windows with
  `np.random.default_rng(0)`, without replacement, sorted to a stable order. The two lengths are
  drawn independently from their own eligible sets. SMOKE: 100 + 100 per length. At n = 2000 per
  (bio, length) an AUROC's SE is ~0.01, so the 0.03 bar stays resolvable; per-window scores are
  carried in the output for any offline bootstrap near the bar.
- **Scoring:** the AlphaGenome API exactly as exp 40's `hf_jobs/40-alphagenome/score.py`:
  `dna_client.create(os.environ["ALPHAGENOME_API_KEY"])`, one `predict_interval` call per window
  with the window interval resized to `SEQUENCE_LENGTH_1MB`, `requested_outputs=[DNASE]`, the
  biosample's own-cell ontology term (tcell CL:0000900, k562 EFO:0002067, gm12878 EFO:0002784),
  8-attempt retry with exponential backoff, and score = mean predicted DNase over the window —
  the centre 2 kb / 4 kb of the returned interval (exp 40 took the centre 1 kb). Implementation
  dedupe, recorded not a design change: the 2 kb and 4 kb windows of the same centre resize to the
  identical 1 MB interval, so both means are read from one API call per unique (chrom, centre).
- **Metrics per (biosample, length):** full AUROC on the scored sample; matched AUROC on the
  GC x CpG o/e 8x8 matched subset within the sample (`matched_mask` verbatim from the templates,
  mseed 0, quantiles computed within the sample, GC/CpG computed from the extracted sequences at
  that length); gap = full − matched.
- **Outputs:** `exp69_{bio}.json` (smoke: `smoke_exp69_{bio}.json`) → `PxALabs/irg-cim-runs`,
  both lengths in one JSON per biosample: the subsampled window ids, per-window scores and labels,
  full/matched AUCs, gap, matched n per 8x8 cell, eligibility/drop counts, mid-match rates, the
  genome download record, API call count and timing. R1/R2 are read offline from the three JSONs.

## 3. Precommitted decision rules

- **R1 (main): PASS** — "AlphaGenome's matched-composition invariance survives context scaling" —
  if the full-minus-matched gap is <= 0.03 at BOTH 2 kb and 4 kb in >= 2 of 3 biosamples.
  **H0 otherwise:** the exp 40 invariance is 1 kb-specific.
- **R2 (reported, no rule):** the matched AUROC trajectory 1 kb → 2 kb → 4 kb per biosample, with
  the 1 kb value taken from exp 40's record (not recomputed here).

## 4. Compute, artefacts and blockers

- API-bound (no GPU). Jobs: smoke `exp69-smoke-tcell` (LIMIT 100), then `exp69-full` x3.
  Image `python:3.10-slim`, flavor `cpu-upgrade` (exp 40 ran `cpu-basic` — fall back to it if the
  flavor is rejected), `--timeout 12h`, secrets `HF_TOKEN` + `ALPHAGENOME_API_KEY`, windows
  mounted at `/input/win`. ~3.6-4k API calls per biosample at ~1 s/call (exp 40: 12.4k calls in
  3.9 h) → expected ~1-2 h per job. Compute cap ~$1.
- Blocker: the AlphaGenome API key and its rate limits (as exp 40); the dedupe plus backoff
  schedule is planned around the exp 40 observed rate.

## 5. What this experiment cannot show

- It scores the API's predictions, not its training; the exp 40 pretraining-circularity caveat
  (ENCODE overlap, including test chromosomes) carries over unchanged.
- A single-track mean readout is a lower bound on what the model could do with a tuned head;
  H0 here means "not invariant for free at 2/4 kb", not "never".
- The subsample makes each gap a sample statistic (~0.01 SE); gaps landing within ~0.01 of the
  bar should be reported with an offline bootstrap rather than read as sharp.
- The 1 kb leg of the R2 trajectory comes from exp 40's jobs; the comparison assumes API
  stability between exp 40 and this run.
