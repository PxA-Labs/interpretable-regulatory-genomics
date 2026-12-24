"""Experiment 45 (shuffle-seeds): multi-seed hardening of the shuffle ladder, one biosample.

Precommitted design and rules: docs/research/shuffle_seeds_plan.md. This script trains and reports
every number the rules need; the R1/R2 verdicts are applied by the analysis step once all runs land.

Usage: python train.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional per-split row cap (smoke only; never full)

All seeds (0, 1, 2) are trained in-job through one identical code path - seed 0 exists in the
literature models but is retrained here so every seed gets identical handling:
  * ShallowCNN, 128-filter template (conv 4->128 width 15, reverse-complement max pooling, linear
    head; AdamW lr 1e-3 wd 0.01, batch 256, <= 60 epochs, early stopping patience 8 on validation
    AUROC, 50% reverse-complement flip augmentation) - copied from
    hf_jobs/42-learningcurves/train_grid.py at nf=128, frac=100, seeds 0/1/2.
  * tuned 6-mer XGBoost, 24-trial validation search (log-uniform space, QuantileDMatrix max_bin 128,
    1500-tree cap, early stopping 40, selection on validation AUROC) - copied from train_grid.py;
    the seed shifts the proposal stream (rng 2301+seed) and the per-trial xgboost seeds
    (1000+1000*seed+i), so seed 0 reproduces the exp-42 protocol exactly.
Shuffle ladder on the GC+CpG matched test windows, algorithms verbatim from run 14
(kaggle/kernels/14-shuffle-ladder/14_shuffle_ladder.py): 6-let shuffles (uShuffle/Euler paths on the
5-mer graph, exact 6-mer counts) and 100 bp block shuffles. The 6-mer XGBoost is the composition-only
reference (6-mer frequencies carry composition, not arrangement); its invariance at the 6-let level
(max |score difference| < 1e-4) is asserted per seed, as in run 14.
Reported per family and seed: matched AUROC at {original, kmer6, block100}, percent of above-chance
matched signal lost per level (relative to that model's original matched AUROC), seed means/SDs,
R1 per-seed gap (CNN 6-let loss minus XGB 6-let loss in percentage points; rule: >= 10 pp in every
seed), R2 block100 AUROC drop (published bound: < 0.010 for every model and seed).
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: {bio}_shuffleseeds.json -> PxALabs/irg-cim-runs; per-seed models -> PxALabs/irg-cim-models
({bio}_exp45_cnn128_seed{n}.safetensors, {bio}_exp45_xgb6_seed{n}.ubj).
"""
import json, os, subprocess, sys, time
from collections import defaultdict

bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert bio in ("tcell", "k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
SEEDS = [0, 1, 2]
BATCH, EPOCHS, PATIENCE, LR, WD, NF, KW = 256, 60, 8, 1e-3, 0.01, 128, 15
NT, XCAP, XES = 24, 1500, 40  # XGB search trials / tree cap / early stopping
if SMOKE:  # smoke only checks plumbing: shrink grids, keep every code path (all seeds, both families)
    EPOCHS, PATIENCE, NT = 3, 2, 4

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb

api = HfApi(token=os.environ["HF_TOKEN"])
T0 = time.time()


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data (templates hf_jobs/39-cim/train.py, 41-minitrack/train.py, 42-learningcurves/train_grid.py) ----------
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
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


OH = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()  # (B, L)
    oh = OH[t][:, :, :4].permute(0, 2, 1)  # (B, 4, L); N positions become all-zero columns
    return oh.float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- shuffles, verbatim from run 14 (kaggle/kernels/14-shuffle-ladder/14_shuffle_ladder.py) ----------
def kshuffle(s, k, rng):
    """Random sequence with exactly the same k-mer counts (and the same first/last (k-1)-mer) as s. k=1: permutation of the bases."""
    if k <= 1:
        a = list(s)
        rng.shuffle(a)
        return "".join(a)
    mm = k - 1
    L = len(s)
    adj = defaultdict(list)
    for i in range(L - mm):
        adj[s[i : i + mm]].append(s[i + 1 : i + mm + 1])
    start, end = s[:mm], s[L - mm :]
    nxt, in_tree = {}, {end}
    nodes = list(adj.keys())
    rng.shuffle(nodes)
    for u in nodes:  # Wilson's algorithm: loop-erased random walks give the last-exit tree
        cur = u
        while cur not in in_tree:
            nxt[cur] = int(rng.integers(len(adj[cur])))
            cur = adj[cur][nxt[cur]]
        cur = u
        while cur not in in_tree:
            in_tree.add(cur)
            cur = adj[cur][nxt[cur]]
    order = {}
    for u, outs in adj.items():
        idx = list(range(len(outs)))
        if u in nxt and u != end:
            last = nxt[u]
            idx.remove(last)
            rng.shuffle(idx)
            idx.append(last)
        else:
            rng.shuffle(idx)
        order[u] = [outs[i] for i in idx]
    ptr = defaultdict(int)
    out, cur = [start], start
    for _ in range(L - mm):
        nx = order[cur][ptr[cur]]
        ptr[cur] += 1
        out.append(nx[-1])
        cur = nx
    return "".join(out)


def block_shuffle(s, blk, rng):
    parts = [s[i : i + blk] for i in range(0, len(s), blk)]
    rng.shuffle(parts)
    return "".join(parts)


def kmer_counts(s, k):
    c = defaultdict(int)
    for i in range(len(s) - k + 1):
        c[s[i : i + k]] += 1
    return dict(c)


_rng = np.random.default_rng(0)
_s = "".join(_rng.choice(list("ACGT"), 1000))
for k in (2, 3, 4, 5, 6):
    t = kshuffle(_s, k, _rng)
    assert len(t) == len(_s) and kmer_counts(t, k) == kmer_counts(_s, k), f"k-let shuffle broke {k}-mer counts"
assert sorted(block_shuffle(_s, 100, _rng)) == sorted(_s)
print("shuffle tests passed", flush=True)

# ---------- ladder levels: the matched test windows, destroyed as in run 14 ----------
midx = np.where(MK)[0]
orig = [seqs[i] for i in np.where(te)[0][midx]]  # midx is test-subset-relative; seqs is the full table
rng = np.random.default_rng(1234)  # one stream per biosample, consumed kmer6 then block100 (run-14 style)
s6 = [kshuffle(s, 6, rng) for s in orig]
sb = [block_shuffle(s, 100, rng) for s in orig]


def frac_ident(a, b):
    return float(np.mean([np.mean(np.frombuffer(x.encode(), np.uint8) == np.frombuffer(y.encode(), np.uint8)) for x, y in zip(a[:500], b[:500])]))


DIAG = {"unit_tests": "k-let preserves exact k-mer counts (k=2..6); block shuffle preserves the base multiset",
        "frac_identical_positions": {"kmer6": frac_ident(s6, orig), "block100": frac_ident(sb, orig)}}
print("ladder built:", len(orig), "matched windows; identical positions kmer6", round(DIAG["frac_identical_positions"]["kmer6"], 3),
      "block100", round(DIAG["frac_identical_positions"]["block100"], 3), flush=True)


def encode(ss):
    return np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in ss])


XO, X6, XB = encode(orig), encode(s6), encode(sb)


def kmer_features(Xe, k=6):  # verbatim from hf_jobs/42-learningcurves/train_grid.py
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


KO, K6, KB = kmer_features(XO), kmer_features(X6), kmer_features(XB)
print("ladder 6-mer features", KO.shape, f"({time.time()-T0:.0f}s)", flush=True)


# ---------- ShallowCNN (128f template, hf_jobs/42-learningcurves/train_grid.py) ----------
class ShallowCNN(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, KW, padding=KW // 2)
        self.fc = nn.Linear(nf, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2])).max(dim=2).values)
        return self.fc(h).squeeze(-1)


def subindex(mask, frac, seed):  # verbatim from train_grid.py; frac=100 -> every row
    idx = np.where(mask)[0]
    rng = np.random.default_rng(seed)
    n = max(int(len(idx) * frac / 100), 64)
    return rng.choice(idx, min(n, len(idx)), replace=False)


@torch.no_grad()
def predict(model, Xarr, bs=2048):
    model.eval(); out = []
    for i in range(0, len(Xarr), bs):
        xb = onehot(Xarr[i:i + bs]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


def train_cnn(nf, frac, seed):  # train_grid.py protocol at nf=128, frac=100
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
        auc = fast_auc(Y[vai], predict(model, XI[vai]))
        if auc > best: best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE: break
    model.load_state_dict(best_state)
    return best, best_state, model


CNN_RES = {}
for seed in SEEDS:
    t0 = time.time()
    val, state, model = train_cnn(NF, 100, seed)
    CNN_RES[seed] = {"val_auc": val,
                     "matched_auc": {"original": fast_auc(yte[MK], predict(model, XO)),
                                     "kmer6": fast_auc(yte[MK], predict(model, X6)),
                                     "block100": fast_auc(yte[MK], predict(model, XB))}}
    save_file({k: v.contiguous() for k, v in state.items()}, "model.safetensors")
    api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"{PFX}{bio}_exp45_cnn128_seed{seed}.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp45 {bio} cnn128 seed{seed}")
    print(f"cnn128 seed{seed}: val {val:.4f} matched {CNN_RES[seed]['matched_auc']['original']:.4f} ({time.time()-t0:.0f}s)", flush=True)


# ---------- tuned 6-mer XGBoost: 24-trial validation search per seed (train_grid.py protocol) ----------
XGB_RES, XGB_INV = {}, {}
KM = kmer_features(XI)  # all rows, as in train_grid.py (train/val feed the search; ladder levels are scored separately)
for seed in SEEDS:
    t0 = time.time()
    tri, vai = np.where(tr)[0], np.where(va)[0]
    dtr = xgb.QuantileDMatrix(KM[tri], Y[tri], max_bin=128)
    dva = xgb.QuantileDMatrix(KM[vai], Y[vai], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301 + seed)  # seed 0 == exp-42 search stream exactly
    best = (-1, None, None, None)

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
    for i in range(NT):
        c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
             "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
             "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
             "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
             "seed": 1000 + 1000 * seed + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        if bst.best_score > best[0]:
            best = (float(bst.best_score), i, bst, c)
    val, trial, bst, cfg = best
    it = (0, int(bst.best_iteration) + 1)
    po = bst.predict(xgb.QuantileDMatrix(KO, ref=dtr, max_bin=128), iteration_range=it)
    p6 = bst.predict(xgb.QuantileDMatrix(K6, ref=dtr, max_bin=128), iteration_range=it)
    pb = bst.predict(xgb.QuantileDMatrix(KB, ref=dtr, max_bin=128), iteration_range=it)
    inv = float(np.abs(p6 - po).max())  # composition reference must be 6-let-invariant (run-14 assertion)
    assert inv < 1e-4, f"6-let shuffle changed 6-mer frequencies: {inv}"
    XGB_INV[seed] = inv
    XGB_RES[seed] = {"val_auc": val, "best_trial": trial, "best_iteration": int(bst.best_iteration), "best_config": cfg,
                     "matched_auc": {"original": fast_auc(yte[MK], po), "kmer6": fast_auc(yte[MK], p6),
                                     "block100": fast_auc(yte[MK], pb)}}
    bst.save_model("model.ubj")
    api.upload_file(path_or_fileobj="model.ubj", path_in_repo=f"{PFX}{bio}_exp45_xgb6_seed{seed}.ubj",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp45 {bio} xgb6 seed{seed}")
    print(f"xgb6 seed{seed}: val {val:.4f} (trial {trial}) matched {XGB_RES[seed]['matched_auc']['original']:.4f} 6let-invariance {inv:.2e} ({time.time()-t0:.0f}s)", flush=True)
    del dtr, dva, bst


# ---------- losses, seed stats, rules ----------
def loss_pct(a0, a):
    base = a0 - 0.5
    return None if base <= 1e-6 else float(100.0 * (1.0 - (a - 0.5) / base))


def family_block(R):
    ps = {}
    for seed, r in R.items():
        a0 = r["matched_auc"]["original"]
        ps[str(seed)] = {"val_auc": r["val_auc"],
                         "matched_auc": r["matched_auc"],
                         "loss_pct": {lv: loss_pct(a0, r["matched_auc"][lv]) for lv in ("kmer6", "block100")},
                         "auroc_drop_block100": a0 - r["matched_auc"]["block100"]}
        for k in ("best_trial", "best_iteration", "best_config"):
            if k in r: ps[str(seed)][k] = r[k]
    # R2 (reported): seed means/SDs of every loss figure (sample SD, ddof=1)
    paths = [("val_auc", ("val_auc",)), ("auroc_drop_block100", ("auroc_drop_block100",)),
             ("matched_auc_original", ("matched_auc", "original")), ("matched_auc_kmer6", ("matched_auc", "kmer6")),
             ("matched_auc_block100", ("matched_auc", "block100")),
             ("loss_pct_kmer6", ("loss_pct", "kmer6")), ("loss_pct_block100", ("loss_pct", "block100"))]
    stats = {}
    for key, path in paths:
        vals = [ps[str(s)][path[0]][path[1]] if len(path) == 2 else ps[str(s)][path[0]] for s in SEEDS]
        vals = [v for v in vals if v is not None]
        stats[key] = {"seed_mean": float(np.mean(vals)) if vals else None,
                      "seed_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
    ps["seed_stats"] = stats
    return ps


FAM = {"cnn128": family_block(CNN_RES), "xgb6": family_block(XGB_RES)}

# R1: for every seed, the 6-let loss for the CNN exceeds the 6-let loss for XGBoost by >= 10 pp
r1 = {"rule": "R1: 6-let loss(CNN) - 6-let loss(XGB) >= 10 pp for every seed; plan-level pass requires this in every biosample",
      "per_seed_pp": {str(s): (None if FAM["cnn128"][str(s)]["loss_pct"]["kmer6"] is None or FAM["xgb6"][str(s)]["loss_pct"]["kmer6"] is None
                               else FAM["cnn128"][str(s)]["loss_pct"]["kmer6"] - FAM["xgb6"][str(s)]["loss_pct"]["kmer6"]) for s in SEEDS}}
gaps = [v for v in r1["per_seed_pp"].values() if v is not None]
r1["min_pp"] = float(min(gaps)) if gaps else None
r1["pass"] = bool(gaps and len(gaps) == len(SEEDS) and all(g >= 10.0 for g in gaps))
# R2 (reported): seed SDs of every loss figure; block100 AUROC drop below 0.010 for every model and seed
drops = {fam: {str(s): FAM[fam][str(s)]["auroc_drop_block100"] for s in SEEDS} for fam in FAM}
r2 = {"rule": "R2 (reported, no rule): seed SDs of all loss figures; published bound: block100 AUROC drop < 0.010 for every model and seed",
      "auroc_drop_block100": drops, "max_drop": float(max(v for f in drops.values() for v in f.values())),
      "all_below_0.010": bool(all(v < 0.010 for f in drops.values() for v in f.values()))}

res = {"exp": 45, "biosample": bio, "smoke": SMOKE, "plan": "docs/research/shuffle_seeds_plan.md",
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "levels": ["original", "kmer6", "block100"],
       "composition_only_reference": "xgb6 (6-mer frequencies: composition without arrangement; 6-let-invariant by construction)",
       "shuffle_diagnostics": {**DIAG, "xgb6_max_abs_score_diff_kmer6_per_seed": {str(s): XGB_INV[s] for s in SEEDS}},
       "families": FAM, "r1": r1, "r2": r2, "wall_seconds": int(time.time() - T0)}
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{bio}_shuffleseeds.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp45 {bio} shuffle-seeds results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
