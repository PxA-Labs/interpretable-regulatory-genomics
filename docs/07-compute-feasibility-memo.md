# 07 - Compute and Feasibility Memo

Purpose: show that the project can be completed on free Kaggle compute, define the compute limits, and record the mitigation and prioritization rules used when planning experiments.

| Field | Value |
|-------|-------|
| Document ID | CFM-001 |
| Status | Living document (planning content from 2026-06-07; "Actual" notes record what the project did) |
| Version | 1.1 |
| Created | 2026-06-07 |
| Last reviewed | 2026-12-09 |
| Owner | Project maintainers |
| Scope | Compute budget, platform choice, bottlenecks, mitigation and scaling rules for the whole project |
| Related docs | [Charter](./01-project-charter.md), [Technical Design](./03-technical-design-document.md), [Modeling Roadmap](./06-modeling-roadmap.md) |

> **Actual (2026-12-09):** Runs 01-33 are done and published. All compute ran on Kaggle (free tier, private kernels), and results were published to Hugging Face (`PxALabs`) from inside Kaggle. No cloud, Colab or local-GPU compute was used for the runs. Language-model (foundation-model) experiments are held back by decision, so the Phase 3 compute plans below were not exercised. The measured figures are in [Section 8](#8-actual-compute-use-runs-01-33). The index of runs is [`experiments/REGISTRY.md`](../experiments/REGISTRY.md); the run protocol is [`kaggle/README.md`](../kaggle/README.md).

## Contents

1. [Why this project is feasible](#1-why-this-project-is-feasible)
2. [Why full genomic transformer training is not feasible initially](#2-why-full-genomic-transformer-training-is-not-feasible-initially)
3. [Expected compute bottlenecks](#3-expected-compute-bottlenecks)
4. [Mitigation strategies](#4-mitigation-strategies)
5. [Cost-conscious experimentation strategy](#5-cost-conscious-experimentation-strategy)
6. [Platform comparison](#6-platform-comparison)
7. [Scaling scenarios](#7-scaling-scenarios)
8. [Actual compute use (runs 01-33)](#8-actual-compute-use-runs-01-33)

<!-- TODO(verify): External figures in Sections 1, 2 and 6 (published model parameter counts, training hardware and cost estimates for DNABERT, DNABERT-2, Nucleotide Transformer, HyenaDNA, Enformer; Kaggle quotas, RAM and disk; Colab and cloud prices) are planning estimates from 2026-06-07 and were not re-checked against primary sources. -->

---

## 1. Why This Project Is Feasible

### 1.1 Core Feasibility Arguments

| Argument | Supporting evidence |
|----------|-------------------|
| **The classification task is well-scoped** | Binary classification of non-coding regions as regulatory vs. non-regulatory is a well-studied problem with established baselines (gkmSVM, DeepSEA, Basset). It does not require novel theoretical breakthroughs. |
| **The data is publicly available** | ENCODE provides pre-curated regulatory annotations (cCREs) freely downloadable. No proprietary data, lab work, or access negotiations required. |
| **Classical ML models are sufficient for baselines** | Logistic regression, random forests, and gradient-boosted trees on k-mer features have been shown to achieve AUROC 0.75–0.85 on regulatory classification tasks. These models train in minutes on CPUs. |
| **Shallow CNNs are lightweight** | A 2-layer CNN with ~200K–500K parameters trains in < 90 minutes on a single Kaggle GPU (T4). This is well within resource limits. |
| **Interpretability tools are mature** | SHAP, scikit-learn feature importance, Captum saliency — all are stable, well-documented Python libraries that run on standard hardware. |
| **The sequence length is manageable** | 1 kb sequences with one-hot encoding produce (1000 × 4) arrays — 4 KB per sample. 100K samples = ~400 MB. Easily fits in Kaggle RAM. |
| **Kaggle infrastructure is sufficient** | Kaggle provides free GPU access (T4/P100), 16 GB RAM, ~20 GB disk — enough for all Phase 1–2 work and limited Phase 3 exploration. |

### 1.2 Comparison to Infeasible Alternatives

| Project type | Typical compute | Feasible here? |
|-------------|----------------|----------------|
| This project (interpretable regulatory prediction) | 1 CPU/GPU session, 2–4 hours | Yes |
| Training DeepSEA-scale CNN from scratch | 1 GPU, several hours | Feasible but not the primary approach |
| Fine-tuning DNABERT-2 (117M params) on small data | 1 GPU, 1–4 hours (limited fine-tuning) | Feasible in Phase 3 |
| Training Enformer from scratch (249M params, 196 kb inputs) | Multi-GPU/TPU, days–weeks | No |
| Training Nucleotide Transformer (2.5B params) | 128+ GPUs, weeks | No |
| Training HyenaDNA-large (6.6M–1.6B params, 1M+ bp) | Multi-GPU, days | No (larger versions) |
| Pretraining a genomic foundation model | Institutional HPC, $10K–$100K+ compute | No |

---

## 2. Why Full Genomic Transformer Training Is Not Feasible Initially

### 2.1 Compute Requirements of Genomic Foundation Models

Large transformer-based genomic models require substantial computational resources:

| Model | Parameters | Training hardware | Training duration | Estimated cost |
|-------|------------|-------------------|-------------------|---------------|
| DNABERT (2021) | ~110M | 8× V100 GPUs | Multiple days | ~$1K–$5K |
| Nucleotide Transformer (2023) | 50M–2.5B | Up to 128× A100 GPUs | Days–weeks | ~$10K–$100K+ |
| HyenaDNA (2023) | 1.6M–1.6B | Multi-GPU (A100s) | Days | ~$1K–$50K+ |
| Enformer (2021) | 249M | TPU v3 pod | Days | ~$10K+ |
| DNABERT-2 (2023) | ~117M | Multi-GPU (A100s) | Days | ~$5K+ |

### 2.2 What Kaggle Cannot Provide for Foundation Model Training

| Requirement | Kaggle reality | Gap |
|-------------|----------------|-----|
| Multi-GPU | Single GPU (T4 or P100) | Cannot parallelize across GPUs |
| GPU memory ≥ 40 GB | 16 GB VRAM (T4) | Cannot fit large batch sizes or long sequences |
| Continuous training for days | Max ~12 hr session, 30 hr/week GPU quota | Cannot sustain multi-day training |
| High-speed interconnect | Not applicable (single machine) | No distributed training |
| Large disk I/O | ~20 GB scratch | Insufficient for large pretraining corpora |

### 2.3 What Kaggle CAN Provide

| Capability | Detail |
|------------|--------|
| **Single-GPU training** | Sufficient for shallow CNNs (200K–2M params), fine-tuning small models |
| **CPU-based ML training** | Sufficient for logistic regression, random forests, XGBoost on tabular features |
| **Pretrained model inference** | Load a pretrained checkpoint (if ≤ 16 GB) and extract embeddings |
| **Limited fine-tuning** | Fine-tune last few layers of a small pretrained model (≤ 200M params) |
| **Feature extraction from pretrained** | Forward pass through frozen pretrained model to get embeddings |
| **SHAP / saliency computation** | CPU or GPU; well within limits for 1000–10,000 samples |
| **Data preprocessing** | Sequence extraction, k-mer computation, one-hot encoding — all CPU-bound, feasible |

---

## 3. Expected Compute Bottlenecks

| Bottleneck | Phase | Severity | Mitigation |
|------------|-------|----------|------------|
| **k-mer computation for k=6** | Phase 1 | Medium | Use sparse matrices; compute in batches; cache results |
| **SHAP computation for large datasets** | Phase 1–2 | Medium | Subsample to 1K–5K samples for SHAP; use TreeExplainer for tree-based models (faster) |
| **CNN training on full dataset** | Phase 2 | Medium | Use mini-batches (64–256); early stopping; limit to 50 epochs |
| **Pretrained model loading** | Phase 3 | High | Use smallest available checkpoint; float16 inference; may need to process in batches |
| **Saliency map computation for full test set** | Phase 2–3 | Low-Medium | Compute for representative subset only (100–1000 samples) |
| **Reference genome loading** | Phase 0–1 | Low | Load per-chromosome; use indexed FASTA (pyfaidx) |
| **Multiple cell-type experiments** | Phase 2 | Medium | Run sequentially; cache intermediate features |

---

## 4. Mitigation Strategies

### 4.1 Memory Management

| Strategy | Implementation |
|----------|---------------|
| Per-chromosome genome loading | Use `pyfaidx` for indexed random access; never load full genome into RAM |
| Sparse k-mer matrices | Use `scipy.sparse.csr_matrix` for k ≥ 5 |
| Float32 precision | Use `np.float32` everywhere; avoid float64 |
| Batch processing | Process sequences in chunks of 10K; write features to disk |
| Garbage collection | Explicit `del` + `gc.collect()` after large operations |
| Lazy data loading (CNN) | Use PyTorch `DataLoader` with on-disk dataset |

### 4.2 Training Time Management

| Strategy | Implementation |
|----------|---------------|
| Early stopping | Stop CNN training if validation loss hasn't improved in 10 epochs |
| Learning rate scheduling | ReduceLROnPlateau to converge faster |
| Limit hyperparameter search | Manual tuning or small random search (20 trials) instead of grid search |
| Cache features | Compute features once, save to `.npz`, reload for model training |
| Use LightGBM over XGBoost | LightGBM is often 2–5× faster for similar accuracy |

### 4.3 Kaggle Quota Management

| Strategy | Detail |
|----------|--------|
| CPU for classical ML | Use CPU runtime for LogReg, RF, XGBoost — doesn't consume GPU quota |
| GPU only for CNN + saliency | Switch to GPU runtime only when training neural models or computing gradients |
| Checkpoint and resume | Save model checkpoints every 5 epochs; restart from checkpoint if session expires |
| Batch notebook runs | Run data preprocessing and feature computation in one session; model training in another |
| Pre-compute features locally | If team has any local GPU, pre-compute and upload features as Kaggle dataset |

---

## 5. Cost-Conscious Experimentation Strategy

### 5.1 Experiment Prioritization

Run the cheapest experiments first to validate assumptions before investing GPU time. Every notebook is first run as a smoke test (small subsample, 1 epoch, 1 seed) before the full push; see the run protocol in [`kaggle/README.md`](../kaggle/README.md).

```text
Priority 1 (CPU, minutes):
  └── LogReg on k=4 k-mers → Sanity check. Is the task learnable?

Priority 2 (CPU, 5–20 min):
  └── RF / XGBoost on full features → Best interpretable baseline.

Priority 3 (CPU, 10–30 min):
  └── SHAP analysis → Feature importance for best classical model.

Priority 4 (GPU, 30–90 min):
  └── Shallow CNN → Does sequence-level learning add value?

Priority 5 (GPU, 1–3 hr):
  └── CNN saliency + filter analysis → Interpretability from DL.

Priority 6 (GPU, 2–4 hr):
  └── Pretrained embedding extraction + classifier → Foundation model test.
```

> **Actual:** Priorities 1-5 were executed (runs 03, 06-15 and later). Priority 6 (pretrained embeddings) is held back by decision and was not run.

### 5.2 Fail-Fast Checkpoints

| Checkpoint | If result is bad... | Action |
|------------|-------------------|--------|
| LogReg AUROC < 0.60 | Task may not be learnable from k-mers alone | Check data pipeline; verify labels; try different k |
| RF AUROC < 0.70 | Features may be insufficient | Add motif features; try different negative sampling |
| CNN AUROC ≤ RF AUROC | CNN doesn't help for this data | Stay with tree-based models; don't invest in deeper DL |
| Pretrained embedding doesn't improve | Embeddings may not capture regulatory info at this scale | Stay with CNN or tree-based; document negative result |

### 5.3 Compute Budget (Monthly)

> **Actual:** No monthly budget was tracked against the Kaggle quota page. GPU use is recorded per run in `run.yaml` as wall-clock hours ([Section 8](#8-actual-compute-use-runs-01-33)).

| Resource | Monthly budget | How used |
|----------|---------------|----------|
| Kaggle GPU hours | ~30 hours/week × 4 = 120 hr/month | CNN training, saliency, pretrained inference |
| Kaggle CPU hours | Effectively unlimited | Classical ML, data processing, feature computation |
| Kaggle disk | ~20 GB per notebook | Dataset storage, feature caches, model artifacts |
| Local machine | Variable (team laptops) | Code development, testing, small experiments |
| Cloud compute (if any) | $0 initially; $50–100/month if funded | Only for Phase 3+ if pretrained models exceed Kaggle limits |

---

## 6. Platform Comparison

| Platform | GPU | RAM | Disk | Session limit | Cost | Best for |
|----------|-----|-----|------|---------------|------|----------|
| **Kaggle** (recommended) | T4 (16 GB) or P100 (16 GB) | 16 GB (GPU), 30 GB (CPU) | ~20 GB | 12 hr; 30 hr/week GPU | Free | All Phase 0–2 work (used for all of runs 01-33) |
| Google Colab (free) | T4 (15 GB) | 12.7 GB | ~100 GB (temp) | Variable; may disconnect | Free | Backup option |
| Google Colab Pro | V100 or A100 | Up to 52 GB | ~100 GB | Longer sessions | $12/month | Phase 3 if needed |
| Local laptop (no GPU) | None | 8–16 GB | Variable | Unlimited | $0 | Development, testing |
| AWS/GCP spot instances | V100/A100 | Configurable | Configurable | Unlimited | $0.50–3/hr | Phase 3–4 if funded |

**Recommendation:** Start with Kaggle for all initial work. Only consider Colab Pro or cloud instances if Phase 3 pretrained experiments require more memory.

---

## 7. Scaling Scenarios

### 7.1 If the project needs more compute in the future

| Scenario | Trigger | Recommended action |
|----------|---------|-------------------|
| Pretrained model doesn't fit in Kaggle GPU memory | Loading DNABERT-2 or larger model | Use smallest checkpoint; try float16; consider Colab Pro |
| Need to run > 30 GPU hours/week | Many CNN experiments or hyperparameter sweeps | Spread across team members' Kaggle accounts; use CPU where possible |
| Need persistent experiment tracking server | Too many experiments for file-based logging | Set up free-tier W&B account (not needed so far; see [08](./08-experiment-tracking-mlops.md)) |
| Need to process more cell types | Expanding from 2 to 10+ cell types | Batch processing; pre-compute features locally |

<!-- TODO(verify): Spreading GPU work across team members' Kaggle accounts may conflict with Kaggle terms of use; check before relying on it. -->

### 7.2 What would require leaving Kaggle entirely

- Training a model with > 500M parameters (not planned).
- Processing sequences > 10 kb at scale (not planned in initial phases).
- Real-time inference serving (not planned initially).
- Multi-GPU distributed training (not planned).

None of these are in scope for the initial project build.

---

---

## 8. Actual compute use (runs 01-33)

Source: `runtime_s` and GPU-hour fields in `experiments/runs/*/run.yaml`. Runtimes are script wall-clock; Kaggle queue and start-up time are not included, and the Kaggle quota page was not read, so GPU hours are an accounting estimate and not the quota figure.

| Item | Measured |
|------|----------|
| Platform | Kaggle only; kernel metadata sets `machine_shape` to `NvidiaTeslaT4` for GPU kernels |
| CPU-only runs | Runs 01 (6,465 s), 17, 18, 21 (428 s), 24 (584 s), 26a (4,936 s), 28 (934 s) |
| Classical baselines (run 03) | 1,501 s total; XGBoost on GPU (`device=cuda`), LR and RF on CPU |
| CNN baselines (run 06) | 3,802 s for 30 CNN runs (5 seeds, 15 epochs); the 90-minute estimate in Section 1 held per notebook |
| CNN tuning sweep (run 07) | 11,663 s (60-epoch cap with learning-rate sweep), exceeding the single-model plan in Section 1 |
| Largest single run | Run 23 (tuning budget): 14,720 s, about 4.2 GPU hours including a timing run |
| Typical per-track GPU use | 0 (CPU runs) to about 4.2 hours; for example run 29: 2.24 h, run 32: 1.59 h, run 33 K562: 2.53 h, run 33 T cell: 1.81 h |
| Hyperparameter search size | Run 23 used up to 64 trials per family, larger than the 20-trial random search in Section 4.2 |
| Large artifacts | Model weights go to Hugging Face model repositories (one per experiment); they are not committed to git |

Observations:

- The feasibility claim held: every executed run fit one Kaggle session on a single T4 or on CPU.
- The hardest budget constraint was wall-clock time of CNN sweeps, not memory. Run 23 stopped one CNN family early with a time guard (`time_guard_s: 15000`) after 36 of 64 trials.

---

*End of Document 07 - Compute and Feasibility Memo*

Next: [08 - Experiment Tracking and MLOps](./08-experiment-tracking-mlops.md)
