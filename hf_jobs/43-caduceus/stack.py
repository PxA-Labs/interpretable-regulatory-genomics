"""Experiment 43: is the Caduceus gain the same signal as the CNN edge?

Precommitted design and rules: docs/research/caduceus_cnn_plan.md. This script trains and reports
per biosample; the aggregate verdict (R1/R2/R3 across biosamples) is applied offline.

Experts (selected on validation only):
  E1  tuned 6-mer XGBoost (24-trial validation search)
  E2  conv CNN (ShallowCNN, n_filters selected on validation from {32,64,128,256}, lr 1e-3)
  E3  XGBoost on the pretrained Caduceus embedding (24-trial validation search)
  E3r same on the random (seed-0 random weights) Caduceus embedding  [R3 control]
Stacking: out-of-fold expert probabilities (5 chromosome-block folds on train), logistic stack
  C1 {E1,E2}, C2 {E1,E2,E3}, C2r {E1,E2,E3r}; seeds 0/1/2 via model seeds / CNN inits.
R2: ShallowCNN trained on the Caduceus expert's out-of-fold residual (label minus Platt-calibrated
  probability) with MSE loss; C2+residual CNN vs C2.
Matched-set AUROC with chromosome-cluster bootstrap (B=2000, seed 0) for all rule comparisons.

Usage: python stack.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional row cap per split (smoke only; never full)
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/emb (PxALabs/irg-lm-embeddings),
  /input/clusters (PxALabs/irg-cluster-assignments).
Outputs: one JSON -> PxALabs/irg-cim-runs as {bio}_cadstack.json; seed-0 CNN safetensors -> PxALabs/irg-cim-models.
"""
import gc as _gcm, json, os, subprocess, sys, time

for _att in range(3):  # transient PyPI read timeouts happen on the cluster
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0: break
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
SEEDS = [0, 1, 2]
BATCH, EPOCHS, PATIENCE, LR, WD, KW = 256, 60, 8, 1e-3, 0.01, 15
NT, XCAP, XES, B = (2 if SMOKE else 24), 1500, 40, (100 if SMOKE else 2000)
NF_PIN = os.environ.get("EXP43_NF")  # optional: pin E2 n_filters (validation-selected) and skip the nf tuning pass
NF_CAND = [int(NF_PIN)] if NF_PIN else ([32] if SMOKE else [32, 64, 128, 256])
XGB_DEV = "cuda"
CNN_EPOCHS = 3 if SMOKE else EPOCHS
CNN_PATIENCE = 2 if SMOKE else PATIENCE
N_FOLDS = 5
api = HfApi(token=tokn)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data (blocks below copied verbatim from the templates) ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
# cluster table and embeddings are row-aligned with the FULL windows table: load before any smoke subsetting
cl_full = pd.read_csv(f"/input/clusters/assignments/clusters_{bio}.csv.gz")
assert (cl_full["id"].values == d["id"].values).all(), "cluster table row order differs from windows table"
EMB_P = np.load(f"/input/emb/caduceus_ph_pretrained/{bio}.npy").astype(np.float32)
EMB_R = np.load(f"/input/emb/caduceus_ph_random/{bio}.npy").astype(np.float32)
assert len(EMB_P) == len(d) and len(EMB_R) == len(d), "embedding rows not aligned with windows"
keep = None
if SMOKE:
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    keep = np.sort(np.array(keep))
    d = d.iloc[keep].reset_index(drop=True)
    EMB_P, EMB_R = EMB_P[keep], EMB_R[keep]
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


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


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# chromosome clusters for the bootstrap (as run 37 stage2)
cid_full = cl_full["cluster_tau0.2"].values
if keep is not None: cid_full = cid_full[keep]
cid = cid_full[te][MK]
ucl, inv = np.unique(cid, return_inverse=True)
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), "clusters", len(ucl), flush=True)


def cluster_ci(pa, pb):  # paired chromosome-cluster bootstrap of AUROC(pb) - AUROC(pa) on the matched test set
    y, a, b = yte[MK], pa[MK], pb[MK]; rng = np.random.default_rng(0)
    members = [np.where(inv == k)[0] for k in range(len(ucl))]; g = []
    for _ in range(B):
        ix = np.concatenate([members[k] for k in rng.integers(0, len(ucl), len(ucl))]); yy = y[ix]
        if yy.min() == yy.max(): continue
        g.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    g = np.array(g)
    return {"point": float(fast_auc(y, b) - fast_auc(y, a)), "lo": float(np.percentile(g, 2.5)), "hi": float(np.percentile(g, 97.5))}


# ---------- features ----------
def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for r_ in range(len(Xe)):
        a = Xe[r_].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[r_] = c / max(c.sum(), 1)
    return Xf


KM = kmer_features(XI)
assert not np.isnan(EMB_P).any() and not np.isnan(EMB_R).any(), "NaN in embeddings"

# chromosome-block folds on train (chr1-14,X,Y grouped contiguously into 5 blocks)
def chrom_key(c):
    c = c[3:]
    return 23 if c == "X" else 24 if c == "Y" else int(c)
tchroms = sorted(set(d.chrom.values[tr]), key=chrom_key)
groups = np.array_split(np.array(tchroms), N_FOLDS)
FOLD = np.full(len(d), -1, dtype=np.int64)
for gi, grp in enumerate(groups):
    FOLD[np.isin(d.chrom.values, grp)] = gi
tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
nonempty = [f for f in range(N_FOLDS) if (FOLD[tr_idx] == f).any()]
if len(nonempty) < 3:  # smoke-only degenerate case: not enough train chromosomes -> random fold assignment
    print(f"WARNING: only {len(nonempty)} non-empty chromosome fold blocks; falling back to random fold assignment", flush=True)
    FOLD[tr_idx] = np.random.default_rng(0).integers(0, N_FOLDS, len(tr_idx))
print("fold chrom blocks:", [["f%d" % gi] + list(g) for gi, g in enumerate(groups)], flush=True)


# ---------- XGBoost experts (search protocol verbatim from the templates) ----------
def free_gpu():  # xgboost device=cuda needs the GPU; torch's caching allocator must be drained first
    _gcm.collect(); torch.cuda.empty_cache(); torch.cuda.ipc_collect()
    print(f"gpu mem after free: {torch.cuda.memory_allocated()/1e9:.2f}GB alloc, {torch.cuda.memory_reserved()/1e9:.2f}GB reserved", flush=True)


def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))


def xgb_search(X, name):
    global XGB_DEV
    dtr = xgb.QuantileDMatrix(X[tr], Y[tr], max_bin=128)
    dva = xgb.QuantileDMatrix(X[va], Y[va], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(X[te], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best = (-1, None, None, None); t0 = time.time()
    for i in range(NT):
        c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
             "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
             "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
             "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": XGB_DEV, "seed": 1000 + i, "max_bin": 128, **c}
        try:
            bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        except xgb.core.XGBoostError as e:  # CUDA OOM fallback: the hist algorithm is identical on CPU
            print(f"  {name}: xgb cuda failed ({str(e)[:120]}); falling back to device=cpu", flush=True)
            XGB_DEV = "cpu"; p["device"] = "cpu"
            bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        if bst.best_score > best[0]:
            bi = int(bst.best_iteration) + 1
            best = (float(bst.best_score), i, p, (bst.predict(dva, iteration_range=(0, bi)), bst.predict(dte, iteration_range=(0, bi))))
    print(f"  {name}: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True)
    return {"val_auc": best[0], "trial": best[1], "params": best[2], "val_p": best[3][0], "test_p": best[3][1]}


def xgb_fit(X, params, fit_rows, pred_rows_list, seed):
    global XGB_DEV
    p = dict(params); p["seed"] = seed; p["device"] = XGB_DEV
    dtr = xgb.QuantileDMatrix(X[fit_rows], Y[fit_rows], max_bin=128)
    dva = xgb.QuantileDMatrix(X[va_idx], Y[va_idx], ref=dtr, max_bin=128)
    try:
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
    except xgb.core.XGBoostError:
        print("  xgb fit: cuda failed; falling back to device=cpu", flush=True)
        XGB_DEV = "cpu"; p["device"] = "cpu"
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
    bi = int(bst.best_iteration) + 1
    dmats = []
    for pr in pred_rows_list:
        dm = xgb.QuantileDMatrix(X[pr], ref=dtr, max_bin=128) if pr is not None else None
        dmats.append(None if dm is None else bst.predict(dm, iteration_range=(0, bi)))
    return dmats


def xgb_expert(X, name):
    """Search on validation, 5-fold chromosome-block OOF train probs (seed 0), per-seed final val/test probs."""
    s = xgb_search(X, name)
    oof = np.full(len(d), np.nan, dtype=np.float32)
    for f in range(N_FOLDS):
        ho = tr_idx[FOLD[tr_idx] == f]; fi = tr_idx[FOLD[tr_idx] != f]
        (ph,) = xgb_fit(X, s["params"], fi, [ho], seed=f)
        oof[ho] = ph
    assert not np.isnan(oof[tr]).any()
    per_seed = {}
    for sd in SEEDS:
        pv, pt = xgb_fit(X, s["params"], tr_idx, [va_idx, te_idx], seed=sd)
        per_seed[sd] = {"val_p": pv, "test_p": pt,
                        "matched_auc": fast_auc(yte[MK], pt[MK]), "full_auc": fast_auc(yte, pt)}
    out = {"name": name, "val_auc": s["val_auc"], "trial": s["trial"], "oof_train_p": oof[tr_idx], "per_seed": per_seed}
    print(f"  {name}: seed0 matched AUC {per_seed[0]['matched_auc']:.4f}", flush=True)
    return out


# ---------- CNN (ShallowCNN verbatim from train_grid.py) ----------
OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class ShallowCNN(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, KW, padding=KW // 2)
        self.fc = nn.Linear(nf, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return self.fc(h).squeeze(-1)


@torch.no_grad()
def predict(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


def train_cnn(nf, seed, fit_rows, target_rows, mode):
    """mode 'clf': BCE on Y, early stop on val AUC. mode 'res': MSE on residual targets, early stop on val MSE.
    Returns best val metric, best state dict, and predictions for each index array in pred_list."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = ShallowCNN(nf).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    fit_idx = np.array(fit_rows)
    ty = (Y[fit_idx].astype(np.float32) if mode == "clf"
          else target_rows[fit_idx].astype(np.float32))
    best, best_state, patience = -1e9, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(CNN_EPOCHS):
        rng.shuffle(fit_idx)
        for i in range(0, len(fit_idx), BATCH):
            bi = fit_idx[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(
                Y[bi].astype(np.float32) if mode == "clf" else target_rows[bi].astype(np.float32)).cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            if mode == "clf":
                loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            else:
                loss = F.mse_loss(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(model, va_idx)
        metric = fast_auc(Y[va_idx], pv) if mode == "clf" else -float(np.mean((pv - (Y[va_idx].astype(np.float32) if mode == "clf" else target_rows[va_idx])) ** 2))
        if metric > best:
            best, patience = metric, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= CNN_PATIENCE: break
    model.load_state_dict(best_state)
    return best, best_state, model


# E2: tune n_filters on validation (seed 0), OOF folds at seed 0, final per-seed val/test preds
if NF_PIN:
    NF_BEST = int(NF_PIN); nf_scores = {}
    print(f"E2 n_filters pinned to {NF_BEST} (validation-selected in a prior identical-code run)", flush=True)
else:
    print("E2: tuning n_filters on validation", flush=True)
    nf_scores = {}
    for nf in NF_CAND:
        v, _, _ = train_cnn(nf, 0, tr_idx, None, "clf")
        nf_scores[nf] = v
        print(f"  nf={nf}: val AUC {v:.4f}", flush=True)
    NF_BEST = max(nf_scores, key=nf_scores.get)
    print("E2 tuned: nf =", NF_BEST, flush=True)

e2_oof = np.full(len(d), np.nan, dtype=np.float32)
for f in range(N_FOLDS):
    ho = tr_idx[FOLD[tr_idx] == f]; fi = tr_idx[FOLD[tr_idx] != f]
    _, _, mdl = train_cnn(NF_BEST, 0, fi, None, "clf")
    e2_oof[ho] = predict(mdl, ho)
assert not np.isnan(e2_oof[tr]).any()
E2 = {"name": "e2_cnn", "nf": int(NF_BEST), "nf_val_auc": {str(k): v for k, v in nf_scores.items()},
      "oof_train_p": e2_oof[tr_idx], "per_seed": {}}
for sd in SEEDS:
    v, state, mdl = train_cnn(NF_BEST, sd, tr_idx, None, "clf")
    pt = predict(mdl, te_idx); pv = predict(mdl, va_idx)
    E2["per_seed"][sd] = {"val_auc": v, "val_p": pv, "test_p": pt,
                          "matched_auc": fast_auc(yte[MK], pt[MK]), "full_auc": fast_auc(yte, pt)}
    if sd == 0:
        save_file({k: v2.contiguous() for k, v2 in state.items()}, "e2_cnn.safetensors")
    print(f"  E2 seed {sd}: val {v:.4f} matched {E2['per_seed'][sd]['matched_auc']:.4f}", flush=True)
mdl = None; free_gpu()  # hand the GPU to xgboost

# ---------- run the XGBoost experts ----------
print("E1: tuned 6-mer XGBoost", flush=True)
E1 = xgb_expert(KM, "e1_kmer6")
print("E3: XGBoost on pretrained Caduceus embedding", flush=True)
E3 = xgb_expert(EMB_P, "e3_caduceus_pretrained")
print("E3r: XGBoost on random Caduceus embedding (R3 control)", flush=True)
E3R = xgb_expert(EMB_R, "e3_caduceus_random")
del KM

# ---------- logistic stacks on OOF probabilities ----------
oof_mat = {"e1": E1["oof_train_p"], "e2": E2["oof_train_p"], "e3": E3["oof_train_p"], "e3r": E3R["oof_train_p"]}
ytr = Y[tr_idx]


def fit_stack(keys):
    Xs = np.stack([oof_mat[k] for k in keys], 1)
    lr = LogisticRegression(penalty=None, max_iter=2000).fit(Xs, ytr)
    return lr


def apply_stack(lr, probs):
    return lr.predict_proba(np.stack(probs, 1))[:, 1]


stacks = {}
for tag, keys in [("c1", ["e1", "e2"]), ("c2", ["e1", "e2", "e3"]), ("c2r", ["e1", "e2", "e3r"])]:
    lr = fit_stack(keys)
    stacks[tag] = {"keys": keys, "coef": lr.coef_.tolist()[0], "intercept": float(lr.intercept_[0]), "lr": lr, "per_seed": {}}
    for sd in SEEDS:
        cols = [E1["per_seed"][sd]["test_p"], E2["per_seed"][sd]["test_p"],
                E3["per_seed"][sd]["test_p"], E3R["per_seed"][sd]["test_p"]]
        colsv = [E1["per_seed"][sd]["val_p"], E2["per_seed"][sd]["val_p"],
                 E3["per_seed"][sd]["val_p"], E3R["per_seed"][sd]["val_p"]]
        keymap = {"e1": 0, "e2": 1, "e3": 2, "e3r": 3}
        ptest = apply_stack(lr, [cols[keymap[k]] for k in keys])
        pval = apply_stack(lr, [colsv[keymap[k]] for k in keys])
        stacks[tag]["per_seed"][sd] = {"val_p": pval, "test_p": ptest,
                                       "matched_auc": fast_auc(yte[MK], ptest[MK]), "full_auc": fast_auc(yte, ptest)}
    print(f"stack {tag} {keys}: seed0 matched {stacks[tag]['per_seed'][0]['matched_auc']:.4f}", flush=True)

# ---------- R2: CNN on the Caduceus expert's residual ----------
platt = LogisticRegression(penalty=None, max_iter=2000).fit(E3["oof_train_p"].reshape(-1, 1), ytr)
cal = lambda p: platt.predict_proba(np.asarray(p, dtype=np.float32).reshape(-1, 1))[:, 1]
resid = np.zeros(len(d), dtype=np.float32)
resid[tr_idx] = Y[tr_idx] - cal(E3["oof_train_p"])
resid[va_idx] = Y[va_idx] - cal(E3["per_seed"][0]["val_p"])  # full-train E3 val predictions
RESCNN = {"nf": int(NF_BEST), "per_seed": {}}
for sd in SEEDS:
    v, state, mdl = train_cnn(NF_BEST, sd, tr_idx, resid, "res")
    pva = predict(mdl, va_idx); pte = predict(mdl, te_idx)
    RESCNN["per_seed"][sd] = {"val_mse": -float(v), "val_p": pva, "test_p": pte,
                              "matched_res_auc": fast_auc(yte[MK], pte[MK])}  # AUROC of the residual prediction itself
    if sd == 0:
        save_file({k: v2.contiguous() for k, v2 in state.items()}, "res_cnn.safetensors")
    print(f"  residual CNN seed {sd}: val MSE {-v:.5f}", flush=True)
mdl = None; free_gpu()

# C2 + residual CNN: logistic on [C2 val prob, residual CNN val prob] fitted on validation, applied to test
c2plus = {}
for sd in SEEDS:
    h = LogisticRegression(penalty=None, max_iter=2000).fit(
        np.stack([stacks["c2"]["per_seed"][0]["val_p"], RESCNN["per_seed"][sd]["val_p"]], 1), Y[va_idx])
    pte = h.predict_proba(np.stack([stacks["c2"]["per_seed"][0]["test_p"], RESCNN["per_seed"][sd]["test_p"]], 1))[:, 1]
    c2plus[sd] = {"coef": h.coef_.tolist()[0], "test_p": pte,
                  "matched_auc": fast_auc(yte[MK], pte[MK]), "full_auc": fast_auc(yte, pte)}
    print(f"  C2+res seed {sd}: matched {c2plus[sd]['matched_auc']:.4f}", flush=True)

# ---------- rule comparisons (chromosome-cluster bootstrap, seed 0 basis) ----------
experts_seed0 = {"e1": E1["per_seed"][0]["test_p"], "e2": E2["per_seed"][0]["test_p"],
                 "e3": E3["per_seed"][0]["test_p"], "e3r": E3R["per_seed"][0]["test_p"]}
matched_auc_seed0 = {k: fast_auc(yte[MK], v[MK]) for k, v in experts_seed0.items()}
best_single = max(matched_auc_seed0, key=matched_auc_seed0.get)
best_single_r = max({"e1": matched_auc_seed0["e1"], "e2": matched_auc_seed0["e2"], "e3r": matched_auc_seed0["e3r"]}, key=lambda k: matched_auc_seed0[k])

res = {"biosample": bio, "smoke": SMOKE, "seeds": SEEDS,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum()), "n_clusters": int(len(ucl))},
       "fold_chrom_blocks": {str(gi): list(g) for gi, g in enumerate(groups)},
       "experts": {
           "e1_kmer6": {"val_auc": E1["val_auc"], "search_trial": E1["trial"],
                        "per_seed": {str(sd): {"matched_auc": E1["per_seed"][sd]["matched_auc"], "full_auc": E1["per_seed"][sd]["full_auc"]} for sd in SEEDS}},
           "e2_cnn": {"nf": int(NF_BEST), "nf_pinned": bool(NF_PIN), "nf_val_auc": {str(k): v for k, v in nf_scores.items()},
                      "per_seed": {str(sd): {"val_auc": E2["per_seed"][sd]["val_auc"], "matched_auc": E2["per_seed"][sd]["matched_auc"], "full_auc": E2["per_seed"][sd]["full_auc"]} for sd in SEEDS}},
           "e3_caduceus_pretrained": {"val_auc": E3["val_auc"], "search_trial": E3["trial"], "emb_dim": int(EMB_P.shape[1]),
                                      "per_seed": {str(sd): {"matched_auc": E3["per_seed"][sd]["matched_auc"], "full_auc": E3["per_seed"][sd]["full_auc"]} for sd in SEEDS}},
           "e3_caduceus_random": {"val_auc": E3R["val_auc"], "search_trial": E3R["trial"],
                                  "per_seed": {str(sd): {"matched_auc": E3R["per_seed"][sd]["matched_auc"], "full_auc": E3R["per_seed"][sd]["full_auc"]} for sd in SEEDS}}},
       "stacks": {tag: {"keys": stacks[tag]["keys"], "coef": stacks[tag]["coef"], "intercept": stacks[tag]["intercept"],
                        "per_seed": {str(sd): {"matched_auc": stacks[tag]["per_seed"][sd]["matched_auc"], "full_auc": stacks[tag]["per_seed"][sd]["full_auc"]} for sd in SEEDS}}
                  for tag in ("c1", "c2", "c2r")},
       "residual_cnn": {"nf": int(NF_BEST), "platt": {"coef": float(platt.coef_[0][0]), "intercept": float(platt.intercept_[0])},
                        "per_seed": {str(sd): {"val_mse": RESCNN["per_seed"][sd]["val_mse"], "matched_res_auc": RESCNN["per_seed"][sd]["matched_res_auc"]} for sd in SEEDS}},
       "c2_plus_residual_cnn": {str(sd): {"coef": c2plus[sd]["coef"], "matched_auc": c2plus[sd]["matched_auc"], "full_auc": c2plus[sd]["full_auc"]} for sd in SEEDS},
       "matched_auc_seed0": matched_auc_seed0, "best_single_seed0": best_single}

# R1: stack C2 vs best single expert (and vs each single expert)
c2t = stacks["c2"]["per_seed"][0]["test_p"]
res["r1_stack_vs_best_single"] = {"best_single": best_single, **cluster_ci(experts_seed0[best_single], c2t)}
res["r1_stack_vs_each"] = {k: cluster_ci(v, c2t) for k, v in experts_seed0.items() if k in ("e1", "e2", "e3")}
# R3 control: same stack with the random embedding must NOT meet R1
c2rt = stacks["c2r"]["per_seed"][0]["test_p"]
res["r3_stack_random_vs_best_single"] = {"best_single": best_single_r, **cluster_ci(experts_seed0[best_single_r], c2rt)}
# R2: C2 + residual CNN vs C2
res["r2_c2plus_vs_c2"] = {str(sd): cluster_ci(c2t, c2plus[sd]["test_p"]) for sd in SEEDS}
# per-seed R1 points (bootstrap basis is seed 0, as precommitted in earlier runs)
res["r1_stack_vs_best_single_per_seed_point"] = {
    str(sd): float(fast_auc(yte[MK], stacks["c2"]["per_seed"][sd]["test_p"][MK]) - matched_auc_seed0[best_single]) for sd in SEEDS}

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{bio}_cadstack.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp43 caduceus-cnn stack {bio}{' smoke' if SMOKE else ''}")
api.upload_file(path_or_fileobj="e2_cnn.safetensors", path_in_repo=f"{bio}_exp43_cnn_f{NF_BEST}_seed0.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp43 {bio} E2 CNN")
api.upload_file(path_or_fileobj="res_cnn.safetensors", path_in_repo=f"{bio}_exp43_rescnn_f{NF_BEST}_seed0.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp43 {bio} residual CNN")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
