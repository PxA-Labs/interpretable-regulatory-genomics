# Experiment 41: pinned ENCODE track files (hg38/GRCh38)

Pinned 2026-12-23 by `tools/pin_tracks.py` with the selection rule fixed in the script docstring
(prefer Stamatoyannopoulos/UW, then most recent release; prefer 'fold change over control',
then 'read-depth normalized signal', then 'signal p-value' bigWigs).

**Documented fallback:** the naive CD8+ T-cell biosample has no released GRCh38 histone ChIP-seq;
tcell histone tracks use the closest available biosample term, CD8-positive alpha-beta T cell.
Verify in a browser before the labels are built, per the repo's UNVERIFIED-marker rule.

| biosample | track | experiment | lab | released | file | output type | md5 | size MB |
|---|---|---|---|---|---|---|---|---|
| tcell | DNase-seq | ENCSR400YJR | John Stamatoyannopoulos, UW |  | ENCFF563KPE | read-depth normalized signal | 6a3a04770a2b863d66f375e9f717fbd0 | 704.3 |
| tcell | H3K4me3 | ENCSR796CSH | John Stamatoyannopoulos, UW |  | ENCFF220LVT | fold change over control | 196c6282b4ec784f8e30f5296819566a | 464.5 |
| tcell | H3K4me1 | ENCSR851DHU | John Stamatoyannopoulos, UW |  | ENCFF140MBA | fold change over control | e0c94b3cfea02ecc5b59818319462de1 | 332.2 |
| tcell | H3K27ac | ENCSR007HLH | John Stamatoyannopoulos, UW |  | ENCFF966FLQ | fold change over control | fd68ff372560197c347c87949eb05165 | 673.7 |
| tcell | H3K27me3 | ENCSR103GGR | John Stamatoyannopoulos, UW |  | ENCFF499VWN | fold change over control | 22c4ea7ab30115d585d1f2fcdd4138d5 | 214.3 |
| k562 | DNase-seq | ENCSR500NAJ | John Stamatoyannopoulos, UW |  | ENCFF105WQJ | read-depth normalized signal | 59122eb1e3df57a17d8e8abe922528ee | 431.4 |
| k562 | H3K4me3 | ENCSR000DWD | John Stamatoyannopoulos, UW |  | ENCFF949BXN | fold change over control | e81c0acc0260aaefc2bd21506f72cc3c | 189.1 |
| k562 | H3K4me1 | ENCSR000EWC | Peggy Farnham, USC |  | ENCFF761XBZ | fold change over control | 8b5260937a5d77f66fbc89975bbb02b9 | 456.9 |
| k562 | H3K27ac | ENCSR000AKP | Bradley Bernstein, Broad |  | ENCFF779QTH | fold change over control | 81aaf56e59eaa1c9742b5e0c8216860f | 236.4 |
| k562 | H3K27me3 | ENCSR000AKQ | Bradley Bernstein, Broad |  | ENCFF517ZXO | fold change over control | 183a215109a7a32ff80022b993c5811a | 126.3 |
| gm12878 | DNase-seq | ENCSR581CCT | John Stamatoyannopoulos, UW |  | ENCFF594DFV | read-depth normalized signal | 824ad3159f814720c4cd1922ccfe507b | 290.9 |
| gm12878 | H3K4me3 | ENCSR000DRY | John Stamatoyannopoulos, UW |  | ENCFF280PUF | fold change over control | b9fd65b0f456160a56cdcec9ac99582e | 310.4 |
| gm12878 | H3K4me1 | ENCSR000AKF | Bradley Bernstein, Broad |  | ENCFF304YFO | fold change over control | b78a2306682d9914e295be16f4ab95e8 | 114.4 |
| gm12878 | H3K27ac | ENCSR000AKC | Bradley Bernstein, Broad |  | ENCFF716VWO | fold change over control | 27d5486e54b34575a71a8a9bf01ca01f | 97.5 |
| gm12878 | H3K27me3 | ENCSR000DRX | John Stamatoyannopoulos, UW |  | ENCFF634WJP | fold change over control | 9e4490915601e61e977f835a39e330d3 | 182.9 |
