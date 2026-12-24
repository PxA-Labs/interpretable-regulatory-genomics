# Caduceus + CNN stack and residual (experiment 43)

Status: **complete.** Precommitted design and rules: `docs/research/caduceus_cnn_plan.md`.
Jobs: exp43-full2 x3 (tcell 1h40m, k562 2h1m, gm12878 2h20m), all COMPLETED. Numbers from
`PxALabs/irg-cim-runs/{bio}_cadstack.json` (experts e1 = tuned 6-mer XGBoost, e2 =
ShallowCNN nf256, e3 = Caduceus frozen-embedding XGBoost; chrom-block-fold logistic
stacks; paired window bootstrap B=2000 seed 0).

**Caveat first:** the Caduceus embedding comes from a model pretrained on hg38 including
our test chromosomes (run 37 caveat); matched-composition AUROC controls composition,
not pretraining overlap.

## Result: **R1 = H0 (1/3) — the stack does not beat the best single expert. R2 = PASS
3/3 — the residual CNN adds signal everywhere.**

R1, stack {e1, e2, e3} minus best single expert (the CNN, in every biosample):

| | T cell | K562 | GM12878 |
|---|---|---|---|
| stack - CNN | +0.0014 [-0.0042, +0.0070] | +0.0018 [-0.0042, +0.0075] | **+0.0063 [+0.0016, +0.0109]** |

CI-positive only in GM12878. At matched composition the Caduceus embedding adds nothing
on top of k-mer + CNN - consistent with run 38's H0, now shown directly against the
strongest single expert.

R2, C2 + residual CNN minus C2 (per seed, all nine CI-positive):

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| T cell | +0.0187 [+0.0123, ...] | +0.0197 | +0.0210 |
| K562 | +0.0188 | +0.0167 | +0.0136 |
| GM12878 | +0.0178 | +0.0171 | +0.0152 |

Seed-mean matched AUROC rises from C2's 0.759/0.780/0.776 to 0.777/0.796/0.795. A CNN
trained on the stack's held-out-fold residuals carries signal the embedding stack lacks:
the CNN and the Caduceus stack have *complementary residuals* even though the embedding
adds nothing as a third expert. The best small-model configuration of this experiment
(C2 + residual) sits at ~0.78-0.80 matched, above any single expert.

**R3 control holds:** replacing the pretrained embedding with the random one does not
meet R1 (+0.0028/-0.0012/+0.0029, all CIs crossing 0) - the verdicts are not capacity
artefacts.

## Reading

The Caduceus arc is now complete and consistent: frozen embeddings add a little over
6-mers alone (run 37b), add nothing over k-mer+CNN as a stacked expert (run 38, exp 43
R1), and fine-tuning destroys what they have (exp 47). But the *residual* view finds
complementarity the *expert* view misses: there is CNN-read signal the stack cannot
represent, worth +0.014-0.021 everywhere. Together with exp 63 (CIM z-features as
hybrid columns, +0.006-0.020), this is the second demonstration that matched-composition
signal exists *beyond* both k-mers and pretrained embeddings - the shortcut-controlled
regime is not information-free, it is composition-free.

Compute: 3 t4-small jobs, ~5 t4-hours (~$3; the failed first fleet cost ~2 t4-h).
Write-up: this file; run record `experiments/runs/20261224_irg-43-caduceus-cnn/`.
