# %% [markdown]
# # 35 - Stage 0 smoke test for the DNA language-model work (HyenaDNA-small and Caduceus-131k, frozen embeddings)
#
# PURPOSE. Housekeeping before any experiment: find out whether two small pretrained DNA language models load on Kaggle at pinned revisions, embed our 1,000 bp windows, how fast they are
# and how much GPU memory they need. NOT an experiment: no hypothesis about regulatory biology is tested and no result from this notebook may be quoted as a finding.
# Context: language-model work was held back until the project owner approved it on 2026-12-11. Plan (stage 0-3) is in the conversation record and will be written into docs/research/ with stage 1.
#
# MODELS (pinned; both run repository code via trust_remote_code, so the exact revisions below were read from the Hugging Face API on 2026-12-11):
#   HyenaDNA small 32k  : LongSafari/hyenadna-small-32k-seqlen-hf  revision 8fe770c78eb13fe33bf81501612faeddf4d6f331  (4,069,168 parameters, BSD-3-Clause)
#   Caduceus ph 131k    : kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16  revision b0477522ac5d044ad03578aa724ec8e4bdbd405b  (7,725,312 parameters, Apache-2.0)
#   Not used: Nucleotide Transformer v2 (CC BY-NC-SA 4.0), DNABERT-2 (licence file not yet read).
#   Pretraining leakage to state in any write-up: both models were pretrained without labels on human reference sequence; assume it includes our test chromosomes (chr19-22).
#
# DESIGN (fixed before the run).
#   data      : T cell GC-matched table (tcell_gc_matched.parquet, kernel irg-02-package-dataset); 1,024 train windows and 1,024 test windows, class-balanced, seed 0.
#   embedding : frozen model, no fine-tuning; mean over positions of the last hidden state; float32 on GPU; batch 64; one forward pass per window (forward strand).
#   per model : (a) load at the pinned revision; (b) embed the 2,048 windows; (c) record seconds per window, peak GPU memory, embedding dimension, NaN count; (d) linear-probe sanity
#               (logistic regression on 1,024 train embeddings, AUROC on 1,024 test) = a plumbing check only; (e) try to load a random-initialised copy from config (control for stage 1).
#   cost      : extrapolate seconds for the 328,505 windows of the three biosamples (T cell 85,180; K562 114,480; GM12878 128,845) at the measured rate.
# ACCEPTANCE (smoke only, written before the run). A model PASSES the smoke if (a)-(c) succeed with zero NaNs and the extrapolated embedding time for all 328,505 windows is at most 3,600 s.
#   A model that cannot be installed or loaded is reported as FAILED with the exact error; the failure is a finding about feasibility on this platform and is not retried with a different model in this notebook.
#   The sanity AUROC has no rule and no claim. It only shows that embeddings are not constant (probe AUROC clearly different from 0.5 or a clear reason why not).
# GUARD. The Caduceus dependencies (mamba-ssm, causal-conv1d) may need compiling; the install is capped at 900 s and a timeout is reported as FAILED, not retried.
# LIMITS. Two models, one biosample, 2,048 windows, forward strand only, mean pooling only; speed and memory depend on the Kaggle GPU assigned (T4 expected).

# %%
import glob, json, os, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
T0 = time.time()
OUT = Path("/kaggle/working/results"); OUT.mkdir(parents=True, exist_ok=True)
SMOKE_N, BATCH, TOTAL_WINDOWS = 1024, 64, 328505
MODELS = {
    "hyenadna_small_32k": dict(repo="LongSafari/hyenadna-small-32k-seqlen-hf", rev="8fe770c78eb13fe33bf81501612faeddf4d6f331"),
    "caduceus_ph_131k": dict(repo="kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16", rev="b0477522ac5d044ad03578aa724ec8e4bdbd405b"),
}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "torch", torch.__version__, flush=True)
m = glob.glob("/kaggle/input/**/tcell_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
d = pd.read_parquet(m[0])
rng = np.random.default_rng(0)
def pick(split):
    s = d[d.split == split]
    pos, neg = s[s.label_binary == 1], s[s.label_binary == 0]
    n = SMOKE_N // 2
    return pd.concat([pos.sample(n, random_state=0), neg.sample(n, random_state=0)]).reset_index(drop=True)
tr, te = pick("train"), pick("test")
print("windows", len(tr), len(te), "lengths", tr.sequence.str.len().describe()[["min", "max"]].tolist(), flush=True)

# %%
def embed(model, tok, seqs, dev):
    out = []
    peak = 0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    for i in range(0, len(seqs), BATCH):
        batch = seqs[i : i + BATCH]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1100, add_special_tokens=False)
        ids = enc["input_ids"].to(dev)
        with torch.no_grad():
            h = model(input_ids=ids)
            h = h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0]
        out.append(h.float().mean(dim=1).cpu().numpy())
    if dev == "cuda":
        torch.cuda.synchronize(); peak = torch.cuda.max_memory_allocated() / 2**30
    return np.concatenate(out), time.time() - t1, peak

RES = {}
for name, cfg in MODELS.items():
    r = {"repo": cfg["repo"], "revision": cfg["rev"], "status": "FAILED"}
    try:
        from transformers import AutoModel, AutoTokenizer, AutoConfig
        if name.startswith("caduceus"):
            t1 = time.time()
            try:
                p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mamba-ssm", "causal-conv1d"], capture_output=True, text=True, timeout=900)
            except subprocess.TimeoutExpired as te_:
                p = subprocess.CompletedProcess([], 124, "", "pip install timed out after 900 s")
            r["pip_mamba_seconds"] = round(time.time() - t1); r["pip_mamba_returncode"] = p.returncode
            r["pip_mamba_tail"] = (p.stderr or p.stdout)[-400:]
        tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["rev"], trust_remote_code=True)
        t1 = time.time()
        model = AutoModel.from_pretrained(cfg["repo"], revision=cfg["rev"], trust_remote_code=True).to(DEV).eval()
        r["load_seconds"] = round(time.time() - t1, 1)
        r["n_params"] = int(sum(p.numel() for p in model.parameters()))
        Xtr, s1, pk1 = embed(model, tok, tr.sequence.tolist(), DEV)
        Xte, s2, pk2 = embed(model, tok, te.sequence.tolist(), DEV)
        n = len(tr) + len(te)
        r.update(embedding_dim=int(Xtr.shape[1]), nan_count=int(np.isnan(Xtr).sum() + np.isnan(Xte).sum()), seconds_per_window=(s1 + s2) / n,
                 peak_gpu_gib=round(max(pk1, pk2), 2), extrapolated_seconds_all_windows=round((s1 + s2) / n * TOTAL_WINDOWS))
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-6), tr.label_binary.values)
        r["sanity_probe_auroc_NOT_A_RESULT"] = round(float(roc_auc_score(te.label_binary.values, clf.decision_function((Xte - Xtr.mean(0)) / (Xtr.std(0) + 1e-6)))), 4)
        r["status"] = "PASS" if (r["nan_count"] == 0 and r["extrapolated_seconds_all_windows"] <= 3600) else "FAIL_COST_OR_NAN"
        try:
            rnd = AutoModel.from_config(AutoConfig.from_pretrained(cfg["repo"], revision=cfg["rev"], trust_remote_code=True), trust_remote_code=True)
            r["random_init_control_loads"] = True; r["random_init_params"] = int(sum(p.numel() for p in rnd.parameters())); del rnd
        except Exception as e:
            r["random_init_control_loads"] = False; r["random_init_error"] = repr(e)[:300]
        del model
        if DEV == "cuda": torch.cuda.empty_cache()
    except Exception as e:
        r["error"] = repr(e)[:600]; r["traceback_tail"] = traceback.format_exc()[-900:]
    RES[name] = r
    print(name, json.dumps({k: v for k, v in r.items() if k != "traceback_tail"}, indent=1), flush=True)

json.dump({"models": RES, "device": DEV, "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None, "torch": torch.__version__, "smoke_windows": SMOKE_N * 2,
           "total_windows_planned": TOTAL_WINDOWS, "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("SMOKE VERDICTS:", {k: v["status"] for k, v in RES.items()}, "runtime", round(time.time() - T0), "s", flush=True)
