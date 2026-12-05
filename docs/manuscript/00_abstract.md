# Abstract (draft)

> Draft status: see `README.md`. Every number is taken from Section 3. Revise after the authors have reviewed the results.

**Background.** Models that predict ENCODE candidate cis-regulatory elements (cCREs) from DNA sequence are often compared with weak baselines, evaluated on easily separable negatives, and interpreted without a null.

**Methods.** We built confound-aware benchmark tables for three biosamples (T cell, K562, GM12878) from ENCODE SCREEN cCREs on GRCh38 with chromosome-level splits, and compared k-mer logistic regression, random forest and gradient-boosted trees
(XGBoost) with two convolutional networks under GC-, CpG- and repeat-matched test sets. We compared XGBoost and CNNs under matched hyperparameter-search budgets, tested filter-to-motif matches against a shuffled-motif null calibrated with planted motifs,
and tested the evaluation split with sequence-similarity clusters and a label-stratified control. Decision rules were written before each run, and all runs, code versions and artefacts are public.

**Results.** Random negatives inflated AUROC by 0.07-0.09 over GC-matched negatives, and GC and CpG content alone separated promoter-like elements from random background at AUROC 0.88-0.90. After GC and CpG matching, k-mer XGBoost scored
0.70-0.76 AUROC, and adding repeat matching lowered every sequence model by a further 0.010-0.025. Tuning XGBoost removed the CNN advantage in T cell and K562, but an architecture search of comparable size for the CNN restored a
matched-test gap of about +0.04 to +0.05 in all three biosamples (single-seed models, convolutional family). In GM12878 the CNN edge was carried by local arrangement at roughly 7-100 bp and was not recovered by longer k-mers.
Only 0.4% of 3,699 first-layer filters matched a known motif at controlled false discovery rate. Under a cluster split AUROC fell by 0.037-0.054, but roughly half to two thirds of that drop disappeared once the test set's size and positive rate were
matched, leaving a residual of +0.016 to +0.028.

**Conclusions.** Reported model comparisons in this area depend heavily on negative-set construction, tuning budget and split design. We provide a reproducible protocol, and we report several results that contradict our own earlier statements.
We make no claims about pretrained language models or about biological mechanism.

**Keywords:** regulatory genomics; cCRE; evaluation; confounding; convolutional neural networks; reproducibility.
