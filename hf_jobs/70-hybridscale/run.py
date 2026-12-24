"""Experiment 70 (hybrid scale): does the CIM z-feature edge over 6-mers grow or shrink with
training volume? Learning curve of the exp 63 hybrid across train fractions {1, 3, 10, 30, 100}%.

Precommitted design and rules: docs/research/exp70_plan.md (written before any exp 70 run). This
script trains and reports per (biosample, fraction); the aggregate R1 verdict (margin
bootstrap-positive at EVERY fraction in >= 2 of 3 biosamples) is read from the three result
JSONs offline, exactly as in exp 63.

Usage: python run.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: per-split row cap (smoke only; never on full)

Per biosample, both exp 63 arms (kmer: tuned 6-mer XGBoost on the 4096 normalized counts;
hybrid: the same search on [6-mer | 128 CIM z-features], 4224 features) at every train fraction:
  - z-features (exp 39 {bio}_full_seed0 CIM, variant=full) and 6-mer features are computed ONCE
    on all rows; val/test are always full; only train rows are subsampled (class-stratified
    per-class round(f% * N_c) draw without replacement, rng(s * 10000 + f), f=100 = identity);
  - per (fraction, arm): the identical rng(2301) 24-trial search runs ONCE on the seed-0
    subsample and only selects the config; the config is refit on the seed s=0/1/2 subsamples
    (booster seed 1000 + trial + 100 * s; the s=0, f=100 cell reproduces exp 63 seed 0);
  - reported: matched/full AUROC per (arm, fraction, seed), and per fraction the paired window
    bootstrap (B=2000, rng 0) of hybrid-minus-kmer matched AUROC on the seed-0 pair, plus that
    pair's matched predictions for offline re-pairing; exp 63's seed-0 result is embedded.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: exp70_{bio}.json -> PxALabs/irg-cim-runs (smoke: smoke_exp70_{bio}.json).
"""
import json, os, subprocess, sys, time

for _att in range(3):  # transient PyPI read timeouts happen on the cluster
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0: break
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
NT, XCAP, XES, BOOT = (2, 1500, 40, 100) if SMOKE else (24, 1500, 40, 2000)
FRACTIONS, FIT_SEEDS, CIM_SEED = [1, 3, 10, 30, 100], [0, 1, 2], 0
N_MOTIFS, WIDTH, N_SEEDED = 128, 19, 64
api = HfApi(token=tokn)
torch.manual_seed(CIM_SEED); np.random.seed(CIM_SEED)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data (helpers verbatim from the exp 63 template) ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i

d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:  # cap per split, balanced
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])  # (N, L) uint8, 4=N


def cpg_oe(seqs_):
    out = np.zeros(len(seqs_), dtype=np.float32)
    for i, s in enumerate(seqs_):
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
TRI = np.where(tr)[0]
print(bio, "train", tr.sum(), "(pos", int(Y[TRI].sum()), ") val", va.sum(), "test", te.sum(),
      "matched", MK.sum(), "smoke", SMOKE, flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a.astype(np.int64)).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- exp 39 CIM (seed 0 for every cell) -> z-features for every window ----------
mpath = hf_hub_download(MODELS_REPO, f"{bio}_full_seed{CIM_SEED}.safetensors", token=tokn)
jpath = hf_hub_download(MODELS_REPO, f"{bio}_full_seed{CIM_SEED}_meta.json", token=tokn)
meta = json.load(open(jpath))
assert meta["variant"] == "full", f"expected exp 39 variant=full, got {meta.get('variant')}"
RANK = int(meta["rank"])


class CIM(nn.Module):
    def __init__(self):
        super().__init__()
        self.motif = nn.Conv1d(4, N_MOTIFS, WIDTH, bias=True)
        self.register_buffer("seed_anchor", torch.zeros(N_SEEDED, 4, WIDTH))  # in exp 39's state dict
        self.w = nn.Parameter(torch.zeros(N_MOTIFS))
        self.a = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
        self.bv = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    def features(self, x):
        s = self.motif(x)
        s_rc = self.motif(rc(x)).flip(dims=[2])
        s = torch.maximum(s, s_rc)
        mx = s.max(dim=2).values
        return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)


cim = CIM().cuda()
cim.load_state_dict(load_file(mpath, device="cuda"))
cim.eval()
Z = np.zeros((len(XI), N_MOTIFS), dtype=np.float32)
with torch.no_grad():
    for i in range(0, len(XI), 2048):
        Z[i:i + 2048] = cim.features(onehot(XI[i:i + 2048]).cuda()).cpu().numpy()
print("z-features from exp 39", bio, "seed", CIM_SEED, "->", Z.shape, flush=True)


# ---------- 6-mer features (verbatim), stacked with z once for all fractions ----------
def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, okk = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; okk &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[okk], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


t0 = time.time()
KM = kmer_features(XI)
KMZ = np.empty((len(XI), KM.shape[1] + N_MOTIFS), dtype=np.float32)
KMZ[:, :KM.shape[1]] = KM
KMZ[:, KM.shape[1]:] = Z
del Z
print(f"6-mer features {KM.shape} in {time.time()-t0:.0f}s", flush=True)


# ---------- fraction subsampling (precommitted in docs/research/exp70_plan.md) ----------
def train_sub(frac, s):
    """Class-stratified frac% subsample of the train split, rng(s*10000+frac); frac=100 = identity."""
    if frac == 100:
        return TRI
    rng = np.random.default_rng(s * 10000 + frac)
    parts = []
    for cls in (1, 0):  # pos then neg, from the same rng
        ci = TRI[Y[TRI] == cls]
        n = max(1, int(round(len(ci) * frac / 100.0)))
        parts.append(rng.choice(ci, min(n, len(ci)), replace=False))
    return np.sort(np.concatenate(parts))


# ---------- the two arms: search once per (frac, arm) on seed 0, refit on seeds 0/1/2 ----------
def xgb_search(F, tri, tag):
    dtr = xgb.QuantileDMatrix(F[tri], Y[tri], max_bin=128)
    dva = xgb.QuantileDMatrix(F[va], Y[va], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best_v, best_cfg, vals = -1.0, None, []; t0 = time.time()

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
    for i in range(NT):
        c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
             "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
             "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
             "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        vals.append(float(bst.best_score))
        if bst.best_score > best_v:
            best_v, best_cfg = float(bst.best_score), {"trial": i, **c, "best_iteration": int(bst.best_iteration)}
    print(f"search {tag}: best val {best_v:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return best_v, best_cfg, vals


def xgb_refit(F, tri, cfg, s, tag):
    dtr = xgb.QuantileDMatrix(F[tri], Y[tri], max_bin=128)
    dva = xgb.QuantileDMatrix(F[va], Y[va], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(F[te], ref=dtr, max_bin=128)
    c = {k: cfg[k] for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree",
                             "min_child_weight", "reg_lambda", "reg_alpha", "gamma")}
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + cfg["trial"] + 100 * s, "max_bin": 128, **c}  # s=0 retrains the search winner
    t0 = time.time()
    bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
    pte = bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1))
    print(f"refit {tag}: val {bst.best_score:.4f} it {int(bst.best_iteration)} ({time.time()-t0:.0f}s)", flush=True)
    return {"val_auc": float(bst.best_score), "best_iteration": int(bst.best_iteration),
            "full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK])}, pte


cells, preds0, timings = {}, {}, {}
for frac in FRACTIONS:
    tf = time.time(); fc = str(frac)
    tri0 = train_sub(frac, 0)
    cells[fc] = {"n_sub": {}, "arm_features": {"kmer": KM.shape[1], "hybrid": KMZ.shape[1]}}
    for s in FIT_SEEDS:
        tri = tri0 if s == 0 else train_sub(frac, s)
        cells[fc]["n_sub"][str(s)] = {"pos": int(Y[tri].sum()), "neg": int(len(tri) - Y[tri].sum())}
    pte0 = {}
    for arm, Ft in (("kmer", KM), ("hybrid", KMZ)):
        v, cfg, vals = xgb_search(Ft, tri0, f"{arm}@{frac}%")
        refits = {}
        for s in FIT_SEEDS:
            tri = tri0 if s == 0 else train_sub(frac, s)
            r, pte = xgb_refit(Ft, tri, cfg, s, f"{arm}@{frac}%s{s}")
            r["full_minus_matched_gap"] = r["full_auc"] - r["matched_auc"]
            refits[str(s)] = r
            if s == 0: pte0[arm] = pte
        cells[fc][arm] = {"search": {"val_auc": v, "config": cfg, "trial_val_aucs": vals}, "refits": refits}
    # paired window bootstrap of hybrid - kmer matched AUROC on the seed-0 pair (exp 63 verbatim)
    y, a, b = yte[MK], pte0["kmer"][MK], pte0["hybrid"][MK]
    brng = np.random.default_rng(0); n = len(y); gaps = []
    for _ in range(BOOT):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        gaps.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    gaps = np.array(gaps)
    cells[fc]["r1_hybrid_minus_kmer_matched_seed0"] = {"point": fast_auc(y, b) - fast_auc(y, a),
                                                       "lo": float(np.percentile(gaps, 2.5)),
                                                       "hi": float(np.percentile(gaps, 97.5))}
    preds0[fc] = {"start": d.start.values[te][MK].astype(int).tolist(), "y": y.astype(int).tolist(),
                  "p_kmer": [round(float(x), 6) for x in a], "p_hybrid": [round(float(x), 6) for x in b]}
    m = cells[fc]["r1_hybrid_minus_kmer_matched_seed0"]
    print(f"frac {frac}%: kmer m0 {cells[fc]['kmer']['refits']['0']['matched_auc']:.4f} "
          f"hyb m0 {cells[fc]['hybrid']['refits']['0']['matched_auc']:.4f} "
          f"margin {m['point']:.4f} [{m['lo']:.4f}, {m['hi']:.4f}] ({time.time()-tf:.0f}s)", flush=True)
    timings[fc] = int(time.time() - tf)

res = {"biosample": bio, "exp": 70, "smoke": SMOKE, "fractions": FRACTIONS, "fit_seeds": FIT_SEEDS,
       "cim_seed": CIM_SEED,
       "n": {"train": int(tr.sum()), "train_pos": int(Y[TRI].sum()), "train_neg": int(len(TRI) - Y[TRI].sum()),
             "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "cim_source": {"exp39_meta": {k: meta[k] for k in ("biosample", "variant", "seed", "rank")}},
       "cells": cells, "timings_s": timings, "pred_matched_seed0": preds0}
try:  # exp 63 seed-0 reference: the frac=100, s=0 cell must reproduce it
    p63 = hf_hub_download(RUNS_REPO, f"exp63_{bio}_seed{CIM_SEED}.json", repo_type="dataset", token=tokn)
    r63 = json.load(open(p63))
    res["exp63_seed0_reference"] = {"kmer_matched_auc": r63["kmer"]["matched_auc"],
                                    "hybrid_matched_auc": r63["hybrid"]["matched_auc"],
                                    "r1_hybrid_minus_kmer_matched": r63["r1_hybrid_minus_kmer_matched"]}
    k70 = res["cells"]["100"]["kmer"]["refits"]["0"]["matched_auc"]
    h70 = res["cells"]["100"]["hybrid"]["refits"]["0"]["matched_auc"]
    print(f"consistency vs exp63 seed0: kmer {k70:.4f} vs {r63['kmer']['matched_auc']:.4f}, "
          f"hybrid {h70:.4f} vs {r63['hybrid']['matched_auc']:.4f}", flush=True)
except Exception as e:
    res["exp63_error"] = str(e)[:200]

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp70_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp70 {bio} hybrid scaling curve")
for fc in [str(f) for f in FRACTIONS]:
    r1 = res["cells"][fc]["r1_hybrid_minus_kmer_matched_seed0"]
    row = [f"{res['cells'][fc][a]['refits'][str(s)]['matched_auc']:.4f}" for a in ("kmer", "hybrid") for s in FIT_SEEDS]
    print(f"frac {fc:>3}%  kmer[s0,s1,s2]={row[0]},{row[1]},{row[2]}  hyb={row[3]},{row[4]},{row[5]}  "
          f"margin {r1['point']:.4f} [{r1['lo']:.4f}, {r1['hi']:.4f}]", flush=True)
print("DONE", flush=True)
