"""Experiment 47: fine-tune Caduceus-ph on the cCRE task, one (biosample, arm, lr, seed) cell.

Precommitted design and rules: docs/research/exp46_48_plans.md section 47. This script trains and
reports; the aggregate verdict (R1/R2/R3) is applied after all runs; the (arm, lr) combination is
selected on validation AUROC at seed 0 per biosample, and seeds 1/2 are completed for the winner.

Usage: python finetune.py BIOSAMPLE ARM LR SEED [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878
  ARM:       adapter (classification head + last Caduceus layer unfrozen) | full (all params)
  LR:        1e-4 | 3e-5          SEED: 0 | 1 | 2
  LIMIT:     optional per-split row cap (smoke only; never for the full run)

Model: kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16 pinned at revision
b0477522ac5d044ad03578aa724ec8e4bdbd405b (run 37, experiments/runs/20261211_irg-37a-lm-embed/run.yaml;
pins mamba-ssm 1.2.0.post1, causal-conv1d 1.2.0.post2, transformers 4.44.2; MKL_THREADING_LAYER=GNU).
Head: attention-mask-aware mean pool of the last hidden state -> Linear(d_model, 1).
Training: batch 8, fp16 autocast (+ GradScaler, disabled automatically if the mamba kernels reject
fp16), AdamW lr <LR> wd 0.01, at most 10 epochs of 300 optimizer steps (fresh random batches each
epoch; a budget-capped "short fine-tune" per the plan's compute estimate), early stopping patience 5
on the AUROC of a fixed 2048-window validation subsample (rng 12345, shared across arms/lrs so the
validation selection is like-for-like). Test set scored once with the best checkpoint.

Baselines (SEED=0 runs only; computed once per biosample and cached as {bio}_ft_baselines.json in
PxALabs/irg-cim-runs with per-window probabilities, reused by sibling seed-0 runs):
  frozen-embedding XGBoost on the pretrained Caduceus embedding (run 37 protocol, 24-trial search,
  embeddings from PxALabs/irg-lm-embeddings, mounted at /input/emb) and tuned 6-mer XGBoost
  (24-trial). R1 = paired window bootstrap (B=2000, seed 0) of fine-tuned minus frozen-embedding
  XGBoost on the GC+CpG 8x8 matched test set (fine-tuned minus 6-mer reported too).
R2: full-minus-matched AUROC gap reported against the 0.03 bar.
R3 (leakage): run 37's run.yaml records that Caduceus was pretrained on hg38 INCLUDING the test
chromosomes chr19-22, and no per-window overlap map is published in irg-lm-embeddings (checked),
so every test window is pretraining-overlapping and the overlapping-vs-non-overlapping contrast is
degenerate; this is reported as not derivable rather than invented.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/emb (PxALabs/irg-lm-embeddings).
Outputs: model safetensors -> PxALabs/irg-cim-models as {bio}_ft_{arm}_lr{lr}_seed{n}; result JSON ->
PxALabs/irg-cim-runs as [{pfx}]{bio}_ft_{arm}_lr{lr}_seed{n}.json.
"""
import json, os, re, subprocess, sys, time

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")  # run 37 fix: MKL conflict in the pip/import step

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
CAD_REPO, CAD_REV = "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16", "b0477522ac5d044ad03578aa724ec8e4bdbd405b"
bio, arm, lr_s, seed_s = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
LIMIT = int(sys.argv[5]) if len(sys.argv) > 5 else None
LR, SEED = float(lr_s), int(seed_s)
assert bio in ("tcell", "k562", "gm12878") and arm in ("adapter", "full") and lr_s in ("1e-4", "3e-5") and seed_s in ("0", "1", "2")
assert LIMIT is None or LIMIT > 0
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
BATCH, EPOCHS, PATIENCE, STEPS_PER_EPOCH, VAL_SUB, WD = 8, 10, 5, 300, 2048, 0.01

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "mamba-ssm==1.2.0.post1", "causal-conv1d==1.2.0.post2", "transformers==4.44.2"], capture_output=True, text=True)
print("pip mamba rc", r.returncode, r.stderr[-3000:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb

api = HfApi(token=tokn)
torch.manual_seed(SEED); np.random.seed(SEED)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data ----------
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
EMB_FULL = np.load(f"/input/emb/caduceus_ph_pretrained/{bio}.npy").astype(np.float32)  # row-aligned with the full table
assert len(EMB_FULL) == len(d), "embedding rows not aligned with windows table"
if SMOKE:  # cap per split, balanced
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    keep = np.sort(np.array(keep))
    d = d.iloc[keep].reset_index(drop=True)
    EMB_FULL = EMB_FULL[keep]
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]


def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)


def matched_mask(gcv, oev, y, nb=8, mseed=0):  # identical to probe.py / notebooks 05-07
    rng = np.random.default_rng(mseed)
    gb = np.digitize(gcv, np.quantile(gcv, np.linspace(0, 1, nb + 1)[1:-1]))
    ob = np.digitize(oev, np.quantile(oev, np.linspace(0, 1, nb + 1)[1:-1]))
    keep = np.zeros(len(y), dtype=bool)
    for g in range(nb):
        for o in range(nb):
            cell = (gb == g) & (ob == o)
            pi, ni = np.where(cell & (y == 1))[0], np.where(cell & (y == 0))[0]
            n = min(len(pi), len(ni))
            if n:
                keep[rng.choice(pi, n, replace=False)] = True
                keep[rng.choice(ni, n, replace=False)] = True
    return keep


MK = matched_mask(gc[te], oe[te], Y[te]); yte = Y[te]
print(bio, arm, "lr", lr_s, "seed", SEED, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- model ----------
from transformers import AutoModel, AutoTokenizer

core = AutoModel.from_pretrained(CAD_REPO, trust_remote_code=True, revision=CAD_REV)
tokz = AutoTokenizer.from_pretrained(CAD_REPO, trust_remote_code=True, revision=CAD_REV)
d_model = getattr(core.config, "d_model", 256)
names = [n for n, _ in core.named_parameters()]
layer_ids = sorted({int(m.group(1)) for n in names for m in [re.search(r"\.layers\.(\d+)\.", n)] if m})
assert layer_ids, "no '.layers.<i>.' parameter names found in the Caduceus checkpoint"
last_layer = layer_ids[-1]
n_params = sum(p.numel() for p in core.parameters())


class FT(nn.Module):
    def __init__(self, core, d_model):
        super().__init__()
        self.core = core
        self.head = nn.Linear(d_model, 1)

    def forward(self, ids):
        h = self.core(input_ids=ids).last_hidden_state  # (B, L, d); all sequences are the same length
        return self.head(h.mean(dim=1)).squeeze(-1)


model = FT(core, d_model)
if arm == "adapter":  # head + last Caduceus layer unfrozen; everything else frozen
    for p in model.parameters(): p.requires_grad = False
    for n, p in model.named_parameters():
        if n.startswith("head.") or f".layers.{last_layer}." in n:
            p.requires_grad = True
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"caduceus rev {CAD_REV[:8]}: {n_params/1e6:.2f}M params, arm {arm}: {n_trainable/1e6:.2f}M trainable (last layer {last_layer})", flush=True)
model = model.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
scaler = torch.cuda.amp.GradScaler()
amp = True

val_sub_idx = np.sort(np.random.default_rng(12345).choice(np.where(va)[0], size=min(VAL_SUB, va.sum()), replace=False))
tr_idx = np.where(tr)[0]


def tok_batch(bi):
    enc = tokz([seqs[i] for i in bi], return_tensors="pt", padding=False, add_special_tokens=False)
    ids = enc["input_ids"]
    m = enc["attention_mask"] if "attention_mask" in enc else torch.ones_like(ids)
    return ids, m


@torch.no_grad()
def predict(idx_np, bs=32):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        bi = idx_np[i:i + bs]
        ids, _ = tok_batch(bi)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            lg = model(ids.cuda()).float()
        out.append(torch.sigmoid(lg).cpu())
    model.train(); return torch.cat(out).numpy()


steps_per_epoch = max(1, min(STEPS_PER_EPOCH, len(tr_idx) // BATCH))
best_val, best_state, patience, amp_note = -1.0, None, 0, "fp16 autocast"
t0 = time.time()
rng = np.random.default_rng(SEED)
for ep in range(EPOCHS):
    rng.shuffle(tr_idx)
    t_ep = time.time()
    for st in range(steps_per_epoch):
        bi = tr_idx[st * BATCH:(st + 1) * BATCH]
        ids, _ = tok_batch(bi)
        yb = torch.from_numpy(Y[bi]).float().cuda()
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(ids.cuda())
                loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), yb)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        except RuntimeError as e:  # mamba kernels rejecting fp16: fall back to fp32
            assert ep == 0 and st == 0, f"autocast failed mid-training: {e}"
            amp, amp_note = False, "fp32 (fp16 autocast failed on first step)"
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            print("AMP disabled:", repr(e)[:200], flush=True)
            opt.zero_grad()
            logits = model(ids.cuda())
            loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), yb)
            loss.backward(); opt.step()
    pv = predict(val_sub_idx)
    vauc = fast_auc(Y[val_sub_idx], pv)
    print(f"epoch {ep}: val AUC {vauc:.4f} ({time.time()-t_ep:.0f}s epoch, {time.time()-t0:.0f}s total)", flush=True)
    if vauc > best_val:
        best_val, patience = vauc, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience += 1
        if patience >= PATIENCE: break
train_seconds = time.time() - t0
model.load_state_dict(best_state)

te_idx = np.where(te)[0]
t1 = time.time()
pte = predict(te_idx)
eval_seconds = time.time() - t1
res = {"exp": 47, "biosample": bio, "arm": arm, "lr": LR, "lr_tag": lr_s, "seed": SEED, "smoke": SMOKE,
       "model": {"repo": CAD_REPO, "revision": CAD_REV, "head": "mean-pool -> linear", "d_model": d_model,
                 "n_params": n_params, "n_trainable": n_trainable, "last_layer_index": last_layer},
       "protocol": {"batch": BATCH, "epochs_max": EPOCHS, "patience": PATIENCE, "steps_per_epoch": steps_per_epoch,
                    "val_subsample": int(len(val_sub_idx)), "val_subsample_rng": 12345, "wd": WD, "precision": amp_note},
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "val_auc": best_val, "full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK]),
       "invariance_gap_full_minus_matched": None, "train_seconds": round(train_seconds, 1), "eval_seconds": round(eval_seconds, 1)}
res["invariance_gap_full_minus_matched"] = res["full_auc"] - res["matched_auc"]  # rule R2 bar: 0.03
res["r3_pretraining_overlap"] = {
    "source": "experiments/runs/20261211_irg-37a-lm-embed/run.yaml",
    "statement": "HyenaDNA and Caduceus were pretrained on hg38 including the test chromosomes chr19-22",
    "per_window_overlap_map_published": False,
    "derivable": False,
    "note": "all test windows are on chr19-22, which are inside the Caduceus hg38 pretraining corpus, so the "
            "overlapping-vs-non-overlapping contrast is degenerate; leakage cannot be excluded by this contrast",
}

# ---------- baselines + R1 (seed-0 runs only; computed once per biosample and cached) ----------
if SEED == 0:
    NT = 2 if SMOKE else 24
    base_path = f"{PFX}{bio}_ft_baselines.json"
    base = None
    try:
        base = json.load(open(hf_hub_download(RUNS_REPO, base_path, repo_type="dataset", token=tokn)))
        print("baselines loaded from repo cache", base_path, flush=True)
    except Exception as e:
        print("baseline cache miss:", repr(e)[:120], flush=True)
    if base is None:
        def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
        def search(X, name):
            dtr = xgb.QuantileDMatrix(X[tr], Y[tr], max_bin=128)
            dva = xgb.QuantileDMatrix(X[va], Y[va], ref=dtr, max_bin=128)
            dte = xgb.QuantileDMatrix(X[te], ref=dtr, max_bin=128)
            rng2 = np.random.default_rng(2301); best = (-1, None, None); tb = time.time()
            for i in range(NT):
                c = {"max_depth": int(rng2.integers(3, 11)), "learning_rate": loguni(rng2, 0.03, 0.3),
                     "subsample": float(rng2.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng2, 0.05, 0.6),
                     "min_child_weight": loguni(rng2, 1, 30), "reg_lambda": loguni(rng2, 0.5, 100),
                     "reg_alpha": loguni(rng2, 1e-3, 10), "gamma": loguni(rng2, 1e-3, 1.0)}
                p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
                bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
                if bst.best_score > best[0]:
                    best = (float(bst.best_score), i, bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)))
            print(f"  {name}: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-tb:.0f}s", flush=True)
            return best

        best_frozen = search(EMB_FULL, "frozen caduceus embedding xgb")
        def kmer_features(Xe, k=6):
            LUT = np.full(256, 4, dtype=np.uint8)
            for i, c in enumerate("ACGT"): LUT[ord(c)] = i
            XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in Xe])
            Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
            for r in range(len(Xe)):
                a = XI[r].astype(np.int64); n = len(a) - k + 1
                idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
                for j in range(k):
                    seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
                c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
                Xf[r] = c / max(c.sum(), 1)
            return Xf
        KM = kmer_features(seqs)
        best_kmer = search(KM, "6-mer xgb")
        base = {"biosample": bio, "smoke": SMOKE, "n_trials": NT,
                "ids": d.id.values[te].tolist(),
                "frozen_prob": [round(float(v), 5) for v in best_frozen[2]],
                "xgb6_prob": [round(float(v), 5) for v in best_kmer[2]],
                "frozen_val_auc": best_frozen[0], "xgb6_val_auc": best_kmer[0],
                "frozen_full_auc": fast_auc(yte, best_frozen[2]), "frozen_matched_auc": fast_auc(yte[MK], best_frozen[2][MK]),
                "xgb6_full_auc": fast_auc(yte, best_kmer[2]), "xgb6_matched_auc": fast_auc(yte[MK], best_kmer[2][MK])}
        jdump(base, "ft_baselines.json")
        api.upload_file(path_or_fileobj="ft_baselines.json", path_in_repo=base_path,
                        repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp47 baselines {base_path}")
    # align cached per-window probabilities by id (cache is test-ordered, but be safe)
    id2f = dict(zip(base["ids"], base["frozen_prob"])); id2k = dict(zip(base["ids"], base["xgb6_prob"]))
    pf = np.array([id2f[i] for i in d.id.values[te].tolist()])
    pk = np.array([id2k[i] for i in d.id.values[te].tolist()])
    res["frozen_emb_xgb_baseline"] = {"val_auc": base["frozen_val_auc"], "full_auc": base["frozen_full_auc"],
                                      "matched_auc": base["frozen_matched_auc"]}
    res["xgb6_baseline"] = {"val_auc": base["xgb6_val_auc"], "full_auc": base["xgb6_full_auc"],
                            "matched_auc": base["xgb6_matched_auc"]}

    def pair_ci(pa, pb):  # paired window bootstrap of AUROC(pb) - AUROC(pa) on the matched test set
        y, a, b = yte[MK], pa[MK], pb[MK]; brng = np.random.default_rng(0); n = len(y); gaps = []
        for _ in range(2000):
            ix = brng.integers(0, n, n); yy = y[ix]
            if yy.min() == yy.max(): continue
            gaps.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
        gaps = np.array(gaps)
        return {"point": float(fast_auc(y, b) - fast_auc(y, a)), "lo": float(np.percentile(gaps, 2.5)), "hi": float(np.percentile(gaps, 97.5))}

    res["r1_ft_minus_frozen_matched"] = pair_ci(pf, pte)   # rule R1
    res["r1_ft_minus_xgb6_matched"] = pair_ci(pk, pte)     # reported alongside

# ---------- upload ----------
tag = f"{bio}_ft_{arm}_lr{lr_s}_seed{SEED}" + ("_smoke" if SMOKE else "")
save_file({k: v.contiguous() for k, v in best_state.items()}, "model.safetensors")
api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"{tag}.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp47 {tag}")
jdump({"biosample": bio, "arm": arm, "lr": LR, "seed": SEED, "repo": CAD_REPO, "revision": CAD_REV,
       "d_model": d_model, "n_params": n_params, "n_trainable": n_trainable}, "meta.json")
api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{tag}_meta.json",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp47 {tag} meta")
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{tag}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp47 {tag} results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
