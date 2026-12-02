# %% [markdown]
# # 17 - Independent re-score of the 21 saved notebook-15 XGBoost models (private HF repo PxALabs/irg-xgboost-longk)
# Notebook 15 saved 21 models (3 biosamples x [k8 x 3 seeds, spaced x 3 seeds, k6_ctrl x 1 seed]) and a results table, but the model card says they were not
# re-scored after export. This kernel downloads the private repo from inside Kaggle, rebuilds the features from the v2.1 matched tables, re-scores every model
# and compares with what notebook 15 recorded. It is pure CPU (no accelerator). Needs a Kaggle Secret HF_TOKEN (write access); the token is never printed.
#
# What notebook 15 recorded (so what can be compared): longk_final.csv holds per-model VALIDATION AUROC only (auroc_val). Test AUROC was recorded only
# as aggregates: longk_ladder.csv, level "original", families xgb_k8 / xgb_spaced, sets full and gc_cpg_matched, seed-mean and seed-ensemble AUROC;
# longk_diagnostics.csv holds the k6_ctrl seed-0 full-test AUROC. We compare exactly those, plus per-model validation AUROC. Per-model test AUROC is
# reported as a new, uncompared number.
#
# PRECOMMITTED READING (written before any run):
#  H1 (models are as published): every model loads and every compared quantity (per-model val AUROC; seed-mean and ensemble test AUROC on the full and
#     GC+CpG-matched sets for k8 and spaced; k6_ctrl full test) reproduces with absolute difference < 5e-4 (threshold of tools/hf/verify_xgb_models.py),
#     all 21 models present, and the SHA-256 manifest matches the downloaded files.
#  H0 (mismatch): any compared quantity differs by >= 5e-4, any model/row is missing, or any hash differs.
#  DECISION RULE: only if H1 holds, the model-card sentence saying the models were not re-scored is replaced by a sentence stating the re-score and the
#  max abs difference; otherwise the card is left unchanged and the mismatch is reported. The report (verification/rescore_report.csv and .md) is
#  pushed to the repo in both cases. The max abs AUROC difference is always reported.
#  Limits: this checks that the stored models and tables are consistent with the v2.1 data and the feature code; it does not check the science. Same
#  feature code and matching procedure as notebook 15 (copied, not imported), so a shared bug would not be detected. Validation AUROC from XGBoost's
#  internal metric vs sklearn may differ by tie handling (expected << 5e-4).
