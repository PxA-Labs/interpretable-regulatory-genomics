"""Stage 2 (experiment 38): does a stack of experts that includes DNA language models beat the best stack without them, at matched composition?
Design and decision rule precommitted in docs/research/lm_mixture_plan.md section 6 (written and pushed before this script was run).
Usage: python stage2.py BIOSAMPLE   (needs HF_TOKEN; reads PxALabs/irg-lm-windows, PxALabs/irg-lm-embeddings, PxALabs/irg-cluster-assignments; writes results/stage2_<biosample>.json)
Experts, trained on train chromosomes, selected on validation (32 trials each): E1 6-mer XGBoost; E2 convolutional network (notebook 33 cnn_conv space, 12 epochs, patience 3, reverse-complement augmentation and averaging);
E3 HyenaDNA-embedding XGBoost; E4 Caduceus-embedding XGBoost; C4 reference: 6-mer + best-of-(HyenaDNA, Caduceus) embedding XGBoost chosen on validation.
Combiners fitted on VALIDATION windows only (logistic regression on expert logits; no composition features): C1 = E1+E2; C2 = E1+E2+E3+E4; C3 = mean of rank-normalised E1-E4; C0 = better of E1, E2 on validation.
Primary: matched-test AUROC of C2 minus C1 with paired cluster-bootstrap 95% interval (B=2000). Secondary (no rule): C2-C4, C3-C1, same comparison on windows inside HyenaDNA/Caduceus pretraining valid/test intervals, per-GC-tercile AUROC.
"""
import json, os, sys, time
import numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download

def jload(p):
    with open(p) as fh:
        return json.load(fh)
def jdump(o, p):
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1)
OUT, WIN = "PxALabs/irg-lm-embeddings", "PxALabs/irg-lm-windows"
tokn = os.environ["HF_TOKEN"]; api = HfApi(token=tokn)
SM = os.environ.get("PROBE_TRIALS")
NT, XCAP, XES, B = int(SM or 32), 1500, 40, 2000
PFX = "results/smoke_" if SM else "results/"

def loguni(rng, lo, hi): return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
def sample_xgb(rng):
    return {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3), "subsample": float(rng.uniform(0.5, 1.0)),
            "colsample_bytree": loguni(rng, 0.05, 0.6), "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
            "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}



import xgboost as xgb
from scipy.stats import rankdata
bio = sys.argv[1]

LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
def encode(seqs): return np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
def kmer_features(XI, k=6):  # as notebook 33
    X = np.zeros((len(XI), 4**k), dtype=np.float32)
    for r in range(len(XI)):
        a = XI[r].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4**k).astype(np.float32); X[r] = c / max(c.sum(), 1.0)
    return X
def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG"); out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out
def matched_mask(gc, oe, y, nb=8, seed=0):  # identical to notebooks 05-07 and 33
    rng = np.random.default_rng(seed)
    gb = np.digitize(gc, np.quantile(gc, np.linspace(0, 1, nb + 1)[1:-1])); ob = np.digitize(oe, np.quantile(oe, np.linspace(0, 1, nb + 1)[1:-1]))
    keep = np.zeros(len(y), dtype=bool)
    for g in range(nb):
        for o in range(nb):
            cell = (gb == g) & (ob == o); pi, ni = np.where(cell & (y == 1))[0], np.where(cell & (y == 0))[0]; n = min(len(pi), len(ni))
            if n: keep[rng.choice(pi, n, replace=False)] = True; keep[rng.choice(ni, n, replace=False)] = True
    return keep
def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

d = pd.read_parquet(hf_hub_download(WIN, f"{bio}_gc_matched.parquet", repo_type="dataset", token=tokn))
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(int); gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)
tr, va, te = [(d.split == s).values for s in ("train", "val", "test")]
MK = matched_mask(gc[te], oe[te], Y[te]); yte = Y[te]
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)
KM = kmer_features(encode(seqs), 6); CMP = np.stack([gc, oe], 1)

import pandas as pd
cl = pd.read_csv(hf_hub_download("PxALabs/irg-cluster-assignments", f"assignments/clusters_{bio}.csv.gz", repo_type="dataset", token=tokn))
assert (cl["id"].values == d["id"].values).all(), "cluster table row order differs from windows table"
cid = cl["cluster_tau0.2"].values[te][MK]
ucl, inv = np.unique(cid, return_inverse=True)
print("matched test windows", int(MK.sum()), "clusters", len(ucl), flush=True)

# Windows inside the HyenaDNA/Caduceus pretraining valid/test intervals (sequences_human.bed, split column), i.e. not seen in their pretraining if that file was the one used (UNVERIFIED for the released checkpoints).
import urllib.request, io
bed = pd.read_csv(io.BytesIO(urllib.request.urlopen("https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed", timeout=120).read()), sep="\t", header=None, names=["chrom", "s", "e", "split"])
chm, st, en = d.chrom.values[te], d.start.values[te], d.end.values[te]; held = np.zeros(len(chm), dtype=bool)
for c in np.unique(chm):
    b = bed[bed.chrom == c].sort_values("s"); 
    if len(b) == 0: continue
    i = np.searchsorted(b.s.values, st[chm == c], side="right") - 1; ok = i >= 0; ii = np.clip(i, 0, len(b) - 1)
    inside = ok & (en[chm == c] <= b.e.values[ii]) & (b.split.values[ii] != "train")
    held[chm == c] = inside
HELD = held[MK]
print("matched test windows", int(MK.sum()), "of which inside pretraining valid/test intervals", int(HELD.sum()), "positives", int(yte[MK][HELD].sum()), flush=True)

def cluster_ci(pa, pb, sel=None):  # paired cluster bootstrap of AUROC(pb) - AUROC(pa) on the matched test set (optionally restricted to a subset)
    keep = np.ones(MK.sum(), dtype=bool) if sel is None else sel
    y, a, b = yte[MK][keep], pa[MK][keep], pb[MK][keep]; rng = np.random.default_rng(0); inv_k = inv[keep]; uk = np.unique(inv_k); members = [np.where(inv_k == k)[0] for k in uk]; ucl_n = len(uk); g = []
    for _ in range(B):
        ix = np.concatenate([members[k] for k in rng.integers(0, ucl_n, ucl_n)]); yy = y[ix]
        if yy.min() == yy.max(): continue
        g.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    g = np.array(g); return {"point": float(fast_auc(y, b) - fast_auc(y, a)), "lo": float(np.percentile(g, 2.5)), "hi": float(np.percentile(g, 97.5))}


import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
DEV = "cuda"
BS, CNN_EPOCHS, CNN_PATIENCE = 256, 12, 3

def pair_ci(pa, pb):  # paired window bootstrap of AUROC(pb) - AUROC(pa) on the matched test set
    y, a, b = yte[MK], pa[MK], pb[MK]; rng = np.random.default_rng(0); n = len(y); g = []
    for _ in range(B):
        ix = rng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        g.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    g = np.array(g); return {"point": float(fast_auc(y, b) - fast_auc(y, a)), "lo": float(np.percentile(g, 2.5)), "hi": float(np.percentile(g, 97.5))}

def search(X, name):  # returns val AUROC, trial index, validation preds, test preds of the validation-best trial
    dtr = xgb.QuantileDMatrix(X[tr], Y[tr], max_bin=128); dva = xgb.QuantileDMatrix(X[va], Y[va], ref=dtr, max_bin=128); dte = xgb.QuantileDMatrix(X[te], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best = (-1, None, None, None); t0 = time.time()
    for i in range(NT):
        c = sample_xgb(rng)
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        if bst.best_score > best[0]: bi = int(bst.best_iteration) + 1; best = (float(bst.best_score), i, bst.predict(dva, iteration_range=(0, bi)), bst.predict(dte, iteration_range=(0, bi)))
    print(f"  {name}: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True)
    return best

def sample_conv(rng):
    return {"depth": int(rng.integers(1, 4)), "filters": int(rng.choice([32, 64, 128, 256])), "kernel": int(rng.choice([7, 11, 15, 21, 31])),
            "dilation": int(rng.choice([1, 2, 4])), "pool": int(rng.choice([2, 4])), "bn": int(rng.integers(0, 2)), "dropout": float(rng.uniform(0.1, 0.5)),
            "lr": loguni(rng, 3e-4, 1e-2), "wd": loguni(rng, 1e-4, 1e-1)}

class ConvNet(nn.Module):
    def __init__(self, c):
        super().__init__(); layers, cin = [], 4
        for l in range(c["depth"]):
            dil = 1 if l == 0 else c["dilation"]
            layers.append(nn.Conv1d(cin, c["filters"], c["kernel"], padding=dil * (c["kernel"] - 1) // 2, dilation=dil))
            if c["bn"]: layers.append(nn.BatchNorm1d(c["filters"]))
            layers.append(nn.ReLU())
            if l < c["depth"] - 1: layers.append(nn.MaxPool1d(c["pool"]))
            cin = c["filters"]
        self.body = nn.Sequential(*layers); self.drop = nn.Dropout(c["dropout"]); self.fc = nn.Linear(2 * c["filters"], 1)
    def forward(self, x):
        h = self.body(x); return self.fc(self.drop(torch.cat([h.amax(-1), h.mean(-1)], -1))).squeeze(-1)

def onehot_batch(idx): return F.one_hot(idx.clamp(max=4), 5)[..., :4].float().permute(0, 2, 1)
def revcomp(idx): return torch.where(idx < 4, 3 - idx, idx).flip(-1)
@torch.no_grad()
def predict(model, X):
    model.eval(); ps = []
    for i in range(0, len(X), 1024):
        xb = X[i:i + 1024].long()
        with torch.autocast(DEV):
            p = (torch.sigmoid(model(onehot_batch(xb))) + torch.sigmoid(model(onehot_batch(revcomp(xb))))) / 2
        ps.append(p.float().cpu())
    return torch.cat(ps).numpy()

XI = encode(seqs); Xtr_t, Xva_t, Xte_t = [torch.from_numpy(XI[m]).to(DEV) for m in (tr, va, te)]; ytr_t = torch.from_numpy(Y[tr]).float().to(DEV)
def run_cnn(i, c):
    seed = 1000 + i; torch.manual_seed(seed); np.random.seed(seed)
    model = ConvNet(c).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1); scaler = torch.cuda.amp.GradScaler()
    best, best_state, bad = -1.0, None, 0
    for ep in range(CNN_EPOCHS):
        model.train(); perm = torch.randperm(len(Xtr_t), device=DEV)
        for j in range(0, len(perm), BS):
            b = perm[j:j + BS]; xb = Xtr_t[b].long(); flip = torch.rand(len(b), device=DEV) < 0.5; xb = torch.where(flip[:, None], revcomp(xb), xb)
            with torch.autocast(DEV): loss = F.binary_cross_entropy_with_logits(model(onehot_batch(xb)), ytr_t[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        auc = fast_auc(Y[va], predict(model, Xva_t)); sched.step(auc)
        if auc > best: best, bad = auc, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CNN_PATIENCE: break
    model.load_state_dict(best_state)
    return float(best), predict(model, Xva_t), predict(model, Xte_t)

def search_cnn():
    r = np.random.default_rng(2302); cfgs = [sample_conv(r) for _ in range(NT)]; best = (-1, None, None, None); t0 = time.time()
    for i, c in enumerate(cfgs):
        v, pv, pt = run_cnn(i, c)
        if v > best[0]: best = (v, i, pv, pt)
        if i % 8 == 0: print(f"  cnn trial {i} val {v:.4f} best {best[0]:.4f} {time.time()-t0:.0f}s", flush=True)
    print(f"  E2 cnn: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True); return best

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def stack(experts):  # fit logistic regression on validation logits, return test scores and coefficients
    Zv = np.stack([logit(e[2]) for e in experts], 1); Zt = np.stack([logit(e[3]) for e in experts], 1)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Zv, Y[va]); return lr.decision_function(Zt), [float(x) for x in lr.coef_[0]]
def rnorm(p): return rankdata(p) / len(p)
def mauc(p): return float(fast_auc(yte[MK], p[MK]))

E1 = search(KM, "E1 6mer"); E2 = search_cnn()
E3 = search(np.load(hf_hub_download(OUT, f"hyenadna_small_pretrained/{bio}.npy", repo_type="dataset", token=tokn)).astype(np.float32), "E3 hyenadna emb")
Ecad = np.load(hf_hub_download(OUT, f"caduceus_ph_pretrained/{bio}.npy", repo_type="dataset", token=tokn)).astype(np.float32)
E4 = search(Ecad, "E4 caduceus emb")
Ehy = np.load(hf_hub_download(OUT, f"hyenadna_small_pretrained/{bio}.npy", repo_type="dataset", token=tokn)).astype(np.float32)
Cc, Ch = search(np.hstack([KM, Ecad]), "c 6mer+caduceus"), search(np.hstack([KM, Ehy]), "c 6mer+hyenadna")
C4 = Cc if Cc[0] >= Ch[0] else Ch; c4_name = "caduceus" if Cc[0] >= Ch[0] else "hyenadna"
s1, w1 = stack([E1, E2]); s2, w2 = stack([E1, E2, E3, E4])
s3 = np.mean([rnorm(e[3]) for e in (E1, E2, E3, E4)], 0); s0 = (E1 if E1[0] >= E2[0] else E2)[3]; s0name = "E1" if E1[0] >= E2[0] else "E2"
SC = {"C0": s0, "C1": s1, "C2": s2, "C3": s3, "C4": C4[3], "E1": E1[3], "E2": E2[3], "E3": E3[3], "E4": E4[3]}
gct = np.digitize(gc[te][MK], np.quantile(gc[te][MK], [1 / 3, 2 / 3]))
rep = {"biosample": bio, "n_clusters_matched_test": int(len(ucl)), "matched_test_in_pretraining_heldout_intervals": int(HELD.sum()), "c0_is": s0name, "c4_is": c4_name,
       "val_auc": {"E1": E1[0], "E2": E2[0], "E3": E3[0], "E4": E4[0], "C4": C4[0]}, "matched_auc": {k: mauc(v) for k, v in SC.items()},
       "stack_coefficients_logit_scale": {"C1[E1,E2]": w1, "C2[E1,E2,E3,E4]": w2},
       "primary_C2_minus_C1_cluster": cluster_ci(s1, s2), "C2_minus_C1_window": pair_ci(s1, s2), "C2_minus_C4_cluster": cluster_ci(C4[3], s2), "C3_minus_C1_cluster": cluster_ci(s1, s3),
       "C2_minus_C1_heldout_intervals_cluster": cluster_ci(s1, s2, HELD) if HELD.sum() > 200 and len(set(yte[MK][HELD])) == 2 else None,
       "per_gc_tercile_matched_auc": {k: [float(fast_auc(yte[MK][gct == t], SC[k][MK][gct == t])) for t in range(3)] for k in ("C1", "C2", "E1", "E2")}}
print(json.dumps({k: rep[k] for k in ("matched_auc", "primary_C2_minus_C1_cluster", "C2_minus_C4_cluster", "C3_minus_C1_cluster", "C2_minus_C1_heldout_intervals_cluster")}), flush=True)
jdump(rep, f"stage2_{bio}.json")
api.upload_file(path_or_fileobj=f"stage2_{bio}.json", path_in_repo=f"{PFX}stage2_{bio}.json", repo_id=OUT, repo_type="dataset", commit_message=f"stage 2 results {bio}")
print("DONE", bio, flush=True)
