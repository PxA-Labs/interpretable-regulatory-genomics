Smoke runs (kernel 20 v1: 1,000 train windows, 2 epochs, 2 models; kernel 20b v1 failed on pickling an NpzFile handle, v2 fixed it and ran with 3 shuffles per motif and 200 motifs).
They only show that the pipeline runs end to end. Nothing here is a result: the CNN (val AUROC 0.536) did not learn at that size.
