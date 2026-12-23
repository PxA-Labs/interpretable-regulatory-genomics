"""Experiment 42: the full learning-curve grid (completing W4.4).

Precommitted design and rules: docs/research/learningcurves_full_plan.md. This script trains and
reports; no rule is applied here - the aggregate verdict needs all three biosamples.

Usage: python train_grid.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional per-cell row cap (smoke only)
Grid (per biosample): ShallowCNN with n_filters in {32, 64, 128, 256} at training fractions
{1, 3, 10, 30, 100}%, seeds 0/1/2 at every cell; tuned 6-mer XGBoost (24-trial validation search)
at the same fractions. lr 1e-3 (middle of the published {3e-4, 1e-3, 3e-3} grid) for all CNNs.
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: one JSON per cell -> PxALabs/irg-cim-runs under grid42/; 100%-data CNN models ->
PxALabs/irg-cim-models under the same naming as the benchmark.
"""
import json, os, subprocess, sys, time

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
api = HfApi(token=tokn)
FRACTIONS = [1, 3, 10, 30, 100]
NFILTERS = [32, 64, 128, 256]
SEEDS = [0, 1, 2]
BATCH, EPOCHS, PATIENCE, LR, WD, KW = 256, 60, 8, 1e-3, 0.01, 15


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:  # tiny sub-grid: cap every split and shrink the grid (smoke only checks plumbing)
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
    FRACTIONS, NFILTERS, SEEDS, EPOCHS, PATIENCE = [1, 100], [32], [0], 3, 2
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


def cpg_oe(ss):
    out = np.zeros(len(ss), dtype=np.float32)
    for i, s in enumerate(ss):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)


def matched_mask(gcv, oev, y, nb=8, mseed=0):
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
    n1 = y.sum(); n0 = len(y) - n1; rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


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


def subindex(mask, frac, seed):
    idx = np.where(mask)[0]
    rng = np.random.default_rng(seed)
    n = max(int(len(idx) * frac / 100), 64)
    return rng.choice(idx, min(n, len(idx)), replace=False)


@torch.no_grad()
def predict(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


def train_cnn(nf, frac, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = ShallowCNN(nf).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    tri = subindex(tr, frac, seed); vai = subindex(va, frac, seed)
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(model, vai)
        auc = fast_auc(Y[vai], pv)
        if auc > best: best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE: break
    model.load_state_dict(best_state)
    return best, best_state, predict(model, np.where(te)[0])


def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


def train_xgb(frac, ntrials=24):
    tri = subindex(tr, frac, 0); vai = subindex(va, frac, 0)
    KM = kmer_features(XI)
    dtr = xgb.QuantileDMatrix(KM[tri], Y[tri], max_bin=128)
    dva = xgb.QuantileDMatrix(KM[vai], Y[vai], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(KM[te], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best = (-1, None, None)

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
    for i in range(ntrials):
        c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
             "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
             "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
             "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
        if bst.best_score > best[0]:
            best = (float(bst.best_score), i, bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)))
    return best


print(bio, "train", tr.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)
PFX = "grid42_smoke_" if SMOKE else "grid42_"
# XGBoost at each fraction (once per biosample)
for frac in FRACTIONS:
    t0 = time.time()
    val, trial, pte = train_xgb(frac, ntrials=(2 if SMOKE else 24))
    res = {"biosample": bio, "model": "xgb6", "frac": frac, "val_auc": val,
           "full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK])}
    jdump(res, "res.json")
    api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{bio}_xgb_frac{frac}.json",
                    repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"grid42 {bio} xgb {frac}%")
    print(f"xgb {frac}%: val {val:.4f} matched {res['matched_auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)

# CNN grid
for nf in NFILTERS:
    for frac in FRACTIONS:
        for seed in SEEDS:
            t0 = time.time()
            val, state, pte = train_cnn(nf, frac, seed)
            res = {"biosample": bio, "model": "cnn", "n_filters": nf, "frac": frac, "seed": seed,
                   "val_auc": val, "full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK])}
            jdump(res, "res.json")
            api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{bio}_cnn_f{nf}_p{frac}_s{seed}.json",
                            repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"grid42 {bio} cnn f{nf} p{frac} s{seed}")
            if frac == 100 and seed == 0:
                save_file({k: v.contiguous() for k, v in state.items()}, "model.safetensors")
                api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"{bio}_grid42_cnn_f{nf}_seed0.safetensors",
                                repo_id=MODELS_REPO, repo_type="model", commit_message=f"grid42 {bio} cnn f{nf}")
            print(f"cnn f{nf} p{frac} s{seed}: val {val:.4f} matched {res['matched_auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
print("DONE", flush=True)
