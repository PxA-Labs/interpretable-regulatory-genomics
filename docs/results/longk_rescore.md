# Re-score of the 21 saved notebook-15 XGBoost models (notebook 17)

Run `20261203_irg-17-rescore-longk-to-hf` (Kaggle `purvanshj009/irg-17-rescore-longk-to-hf`, CPU, run by the user on 2026-12-03). The model card of `PxALabs/irg-xgboost-longk` said the 21 models were not re-scored after export. This kernel downloads the repo inside Kaggle, rebuilds features from the v2.1 matched tables, re-scores every model and compares with what notebook 15 recorded. H1/H0, the 5e-4 tolerance and the decision rule were committed in the notebook header before any result existed (commit ee8923a).

Source of the numbers: the report `verification/rescore_report.md` in the public HF repo `PxALabs/irg-xgboost-longk` (read 2026-12-03). The report was pushed to HF by the kernel; it is not copied into this repository, so the table below is a transcription of it.

## Result

- Models scored: 21 of 21. Missing: none.
- SHA-256 manifest mismatches: none.
- Max absolute AUROC difference over all compared quantities: **4.71e-08** (tolerance 5e-04).
- Verdict: **agrees** (H1 holds under the precommitted rule).

| check | n | max abs diff |
|---|---|---|
| test_auroc_ctrl_seed0 | 3 | 1.11e-16 |
| test_auroc_ensemble | 12 | 2.02e-08 |
| test_auroc_seed_mean | 12 | 4.71e-08 |
| val_auroc_per_model | 21 | 1.15e-08 |

Recorded values compared: `results/longk_final.csv` (per-model validation AUROC), `results/longk_ladder.csv` (level original; seed-mean and ensemble test AUROC, full and GC+CpG-matched sets, k8 and spaced) and `results/longk_diagnostics.csv` (k6_ctrl seed 0, full test). Per-model test AUROC was never recorded in notebook 15, so those numbers are new and uncompared (`rescore_test_auroc_per_model.csv`, written by the kernel to the same HF folder).

## What this does and does not show

- It shows the stored models and the notebook-15 tables are mutually consistent with the v2.1 data, to about 5e-08 in AUROC.
- It does **not** check the science or the feature code independently. The re-score reuses the notebook-15 feature and matching code (copied, not imported), so a bug shared with notebook 15 would not be detected.
- Per-model test AUROC has no recorded counterpart to compare with.

## Not verified here

- Whether the kernel edited the model-card sentence (regex match was never confirmed). Check the card on HF.
- The kernel log is not committed.

## History and disclosure

Kernel version 1 was queued by the Kaggle CLI when the agent pushed the kernel and ended in ERROR after about 30 s; the log showed a failed `get_secret("HF_TOKEN")` followed by an HTTP 400 / connection error. The missing secret is the builder's inference and was not confirmed. Nothing was scored or pushed to HF in that attempt. The user later ran the kernel with the secret attached; it completed and the report files were listed on HF.
