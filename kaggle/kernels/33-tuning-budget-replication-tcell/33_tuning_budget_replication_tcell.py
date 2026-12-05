# %% [markdown]
# # 33 - Tuning-budget replication: does the GM12878 result of notebook 23 (CNN edge over XGBoost survives equal tuning budgets) repeat on K562 and T cell? (experiment W2.4, replication)
#
# Notebook 23 (docs/results/tuning_budget.md) ran random search for XGBoost and two CNN families on GM12878 only: precommitted outcome H0 (gap CNN minus XGBoost on the GC+CpG-matched test set
# did not close: +0.051 conv at N = 64, +0.025 attention at N = 32). This notebook repeats the SAME protocol on K562 and T cell (one Kaggle kernel per biosample, identical code, only the BIO and TLIM_S lines differ).
# State of notebook 23 replicated = the final one that actually ran (kernel v4), including the two pre-run changes recorded in its write-up: (i) the N = 1 comparison uses absolute gap size (header amendment);
# (ii) cnn_attn pooling choices {4, 8} (the search-space change, here moot because cnn_attn is omitted). Search spaces and sampler seeds are copied unchanged, so trial i of a family uses the SAME configuration and
# training seed (1000 + i) on every biosample; only the data differ.
#   * xgb       : max_depth 3-10, learning_rate 0.03-0.3 (log), subsample, colsample_bytree (log), min_child_weight, lambda, alpha, gamma; 6-mer frequencies; cap 1,500 trees, patience 40, max_bin 128.
#   * cnn_conv  : conv stack, depth 1-3, filters {32,64,128,256}, kernel {7,11,15,21,31}, dilation {1,2,4} (layers 2-3), pool {2,4}, batchnorm {0,1}, dropout, lr, weight decay; global max + mean head.
# Every trial: one training run (seed fixed by trial index), early stopping on VALIDATION AUROC (CNN: max 12 epochs, patience 3; strand-averaged predictions).
# Selection of a trial uses VALIDATION AUROC only. The test chromosomes are scored ONCE, after the whole search has finished, for all trials, and only the trial chosen by validation enters any reported test number.
# Splits: same chromosome splits as notebooks 07-15 (K562 81,079 / 17,538 / 15,863 train / val / test windows; T cell 59,568 / 13,190 / 12,422), GC+CpG-matched test sets of 9,940 (K562) and 6,514 (T cell) windows.
#
# DESIGN CHOICES MADE BEFORE ANY RUN (deviations from notebook 23, each documented in the write-up):
#   D1. cnn_attn is OMITTED (it hit the wall-clock guard at 36 of 64 trials in notebook 23 and its cost does not fit the budget). The CNN family replicated is cnn_conv only.
#   D2. Trial pools: the schedule is [xgb_i, cnn_conv_i for i < 32], then [xgb_i, cnn_conv_i for 32 <= i < 64], under a per-kernel wall-clock guard. If the guard stops the second stage, the
#       reached pool is reported and N_MAX falls to the largest power of two <= both pools (32 if the pool is incomplete). Notebook 23 interleaved a cnn_attn stage between the two; with two families that stage is gone.
#   D3. Output file names carry the biosample prefix so that the two kernels' outputs and the existing GM12878 files cannot collide.
#   D4. The attention-family part of the precommitted rule (below) cannot be evaluated; the rule is applied to cnn_conv alone. This weakens the match to notebook 23 (whose H0 required both families).
# COST CONTROL (budget for the whole track: 6 GPU-hours HARD ceiling, smoke + full, shared quota): a timing smoke (mode gpu_time: full data, 2 trials per family) is run first on each biosample;
# the full-run guard TLIM_S is set from it (value fixed in the commit that precedes the full run). Notebook 23 measured, on GM12878 (91,717 training windows) on a T4: xgb about 45 s and cnn_conv about 104 s
# per trial (64 trials: 2,852 s and 6,642 s). Prior estimate before any smoke, scaling by training-set size: K562 (88% of GM12878 windows) 64 + 64 trials about 8,400 s; T cell (65%) about 6,200 s;
# both plus the smokes about 4.5 GPU-h of the 6 GPU-h ceiling. Smoke and guard values are recorded in the run record.
#
# PRECOMMITTED READING (the notebook-23 rule copied verbatim, with biosamples added; written before any run of this notebook):
#  Primary metric: test AUROC on the GC+CpG-matched set, per biosample (K562; T cell); gap = CNN family minus XGBoost, each at its validation-selected trial among the first N, N = N_MAX
#  (largest power of two <= both pools, expected >= 16).
#  H1 (gap tends to 0 as budgets equalise): at N_MAX the gap, with 95% test-window bootstrap interval (500 replicates, for the trials selected on the full pool of those N_MAX trials
#     in the observed order), INCLUDES 0 or is negative for BOTH CNN families, and the expected gap over random orders at N_MAX is smaller IN ABSOLUTE VALUE than at N = 1 (amended before any run: a random single CNN trial can be worse than a random XGBoost trial, so the signed gap at N = 1 may be negative).
#  H0 (edge survives equal tuning): the interval EXCLUDES 0 on the positive side for BOTH CNN families at N_MAX.
#  Mixed otherwise (one family; or the interval excludes 0 but the gap shrank by more than half from N = 1): reported as "partly", with the sizes.
#  Also reported (no rule): expected best validation AUROC vs N for every family with its 10-90% range over orders; the gap on the full test set; seconds per trial.
#  Interpretation limits stated in advance: ONE biosample per kernel; one seed per trial (training noise sits inside the search-order spread, not separated from it); expected-best curves for N near M
#  are computed from a finite pool without replacement, so their spread is understated; equal N is not equal compute (see seconds); XGBoost uses 6-mers, CNNs use raw sequence;
#  the notebook-13 CNN edge was for 3-5 seed ensembles, here single models, so the sizes are not comparable to +0.012/+0.020; a flat gap does not show the search is converged (curves may still be rising at N_MAX).
#  Application of the rule here (D4): "BOTH CNN families" reads as "the one CNN family run (cnn_conv)".
#  Replication wording, precommitted: the GM12878 pattern ("gap does not close", H0) is called REPRODUCED in a biosample if the rule gives H0 there, NOT reproduced if it gives H1,
#  PARTLY reproduced if it gives mixed. Comparability to GM12878 is limited to cnn_conv at the same N with the same configurations and seeds; the GM12878 attention result is not replicated.
# No pretrained language models.

# %%
import glob, json, os, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
T0 = time.time()
MODE = os.environ.get("IRG_MODE", "full")  # full | gpu_time (full data, 2 trials per family) | cpu_smoke (subsample, 2 trials, tiny caps)
assert MODE in ("full", "gpu_time", "cpu_smoke")
BIO = "tcell"  # differs between the two kernels (k562 | tcell), as does TLIM_S
TLIM_S = 7000 if MODE == "full" else 100000  # fixed after the timed smokes (K562 430 s, T cell 348 s for 2 trials per family): guard keeps both full kernels plus smokes under 4.7 GPU-h
TRIAL_RESERVE_S = 300
POOL_MAX = 64
if MODE == "full":
    CNN_EPOCHS, CNN_PATIENCE, XCAP, XES, R_ORD, B_BOOT, STAGE_N = 12, 3, 1500, 40, 2000, 500, (32, 64)
elif MODE == "gpu_time":
    CNN_EPOCHS, CNN_PATIENCE, XCAP, XES, R_ORD, B_BOOT, STAGE_N = 12, 3, 1500, 40, 200, 20, (2, 2)
else:
    CNN_EPOCHS, CNN_PATIENCE, XCAP, XES, R_ORD, B_BOOT, STAGE_N = 1, 1, 30, 5, 200, 20, (2, 2)
BS = 256
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("/kaggle/working/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
m = glob.glob("/kaggle/input/**/gm12878_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
XDEV = DEV
GPU_NAME = torch.cuda.get_device_name(0) if DEV == "cuda" else "none"
print("mode", MODE, "device", DEV, GPU_NAME, "torch", torch.__version__, "xgboost", xgb.__version__)

# %% [markdown]
# ## Data, features, matching (same procedure as notebooks 07 and 11)

# %%
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i


def encode(seqs):
    return np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


def kmer_features(XI, k=6):
    X = np.zeros((len(XI), 4**k), dtype=np.float32)
    for r in range(len(XI)):
        a = XI[r].astype(np.int64)
        n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j : j + n]
            ok &= seg < 4
            idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4**k).astype(np.float32)
        X[r] = c / max(c.sum(), 1.0)
    return X


def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = len(s)
        c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


def matched_mask(gc, oe, y, nb=8, seed=0):  # identical to notebooks 05-07
    rng = np.random.default_rng(seed)
    gb = np.digitize(gc, np.quantile(gc, np.linspace(0, 1, nb + 1)[1:-1]))
    ob = np.digitize(oe, np.quantile(oe, np.linspace(0, 1, nb + 1)[1:-1]))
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


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


d = pd.read_parquet(DATA / f"{BIO}_gc_matched.parquet")
if MODE == "cpu_smoke":
    d = d.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 1500), random_state=0)).reset_index(drop=True)
seqs = d.sequence.tolist()
Y = d.label_binary.values.astype(int)
tr, va, te = [(d.split == s).values for s in ("train", "val", "test")]
XI = encode(seqs)
yt = Y[te]
MK = matched_mask(d.gc.values[te], cpg_oe(seqs)[te], yt)
SETS = {"full": np.ones(te.sum(), dtype=bool), "gc_cpg_matched": MK}
print(f"train {tr.sum()} val {va.sum()} test {te.sum()} matched {MK.sum()}; seq length {XI.shape[1]}", flush=True)
KM = kmer_features(XI, 6)
dtr = xgb.QuantileDMatrix(KM[tr], Y[tr], max_bin=128)
dva = xgb.QuantileDMatrix(KM[va], Y[va], ref=dtr, max_bin=128)
dte = xgb.QuantileDMatrix(KM[te], ref=dtr, max_bin=128)
del KM
Xtr_t = torch.from_numpy(XI[tr]).to(DEV)
Xva_t = torch.from_numpy(XI[va]).to(DEV)
Xte_t = torch.from_numpy(XI[te]).to(DEV)
ytr_t = torch.from_numpy(Y[tr]).float().to(DEV)
print(f"[{time.time()-T0:.0f}s] data ready", flush=True)

# %% [markdown]
# ## Search spaces and trial runners

# %%
def loguni(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_xgb(rng):
    return {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3), "subsample": float(rng.uniform(0.5, 1.0)),
            "colsample_bytree": loguni(rng, 0.05, 0.6), "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
            "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}


def sample_conv(rng):
    return {"depth": int(rng.integers(1, 4)), "filters": int(rng.choice([32, 64, 128, 256])), "kernel": int(rng.choice([7, 11, 15, 21, 31])),
            "dilation": int(rng.choice([1, 2, 4])), "pool": int(rng.choice([2, 4])), "bn": int(rng.integers(0, 2)), "dropout": float(rng.uniform(0.1, 0.5)),
            "lr": loguni(rng, 3e-4, 1e-2), "wd": loguni(rng, 1e-4, 1e-1)}


SAMPLERS = {"xgb": (sample_xgb, 2301), "cnn_conv": (sample_conv, 2302)}
CFGS = {}
for fam, (fn, sd) in SAMPLERS.items():
    r = np.random.default_rng(sd)
    CFGS[fam] = [fn(r) for _ in range(POOL_MAX)]


class ConvNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        layers, cin = [], 4
        for l in range(c["depth"]):
            dil = 1 if l == 0 else c["dilation"]
            layers.append(nn.Conv1d(cin, c["filters"], c["kernel"], padding=dil * (c["kernel"] - 1) // 2, dilation=dil))
            if c["bn"]:
                layers.append(nn.BatchNorm1d(c["filters"]))
            layers.append(nn.ReLU())
            if l < c["depth"] - 1:
                layers.append(nn.MaxPool1d(c["pool"]))
            cin = c["filters"]
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(c["dropout"])
        self.fc = nn.Linear(2 * c["filters"], 1)

    def forward(self, x):
        h = self.body(x)
        return self.fc(self.drop(torch.cat([h.amax(-1), h.mean(-1)], -1))).squeeze(-1)


NETS = {"cnn_conv": ConvNet}


def onehot_batch(idx):
    return F.one_hot(idx.clamp(max=4), 5)[..., :4].float().permute(0, 2, 1)


def revcomp(idx):
    return torch.where(idx < 4, 3 - idx, idx).flip(-1)


@torch.no_grad()
def predict(model, X):
    model.eval()
    ps = []
    for i in range(0, len(X), 1024):
        xb = X[i : i + 1024].long()
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            p = (torch.sigmoid(model(onehot_batch(xb))) + torch.sigmoid(model(onehot_batch(revcomp(xb))))) / 2
        ps.append(p.float().cpu())
    return torch.cat(ps).numpy()


def run_cnn(fam, i):
    c, seed = CFGS[fam][i], 1000 + i
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = NETS[fam](c).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    best, best_state, bad, nep = -1.0, None, 0, 0
    for ep in range(CNN_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=DEV)
        for j in range(0, len(perm), BS):
            b = perm[j : j + BS]
            xb = Xtr_t[b].long()
            flip = torch.rand(len(b), device=DEV) < 0.5
            xb = torch.where(flip[:, None], revcomp(xb), xb)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(onehot_batch(xb)), ytr_t[b])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        auc = fast_auc(Y[va], predict(model, Xva_t))
        sched.step(auc)
        nep = ep + 1
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CNN_PATIENCE:
                break
    model.load_state_dict(best_state)
    return float(best), nep, predict(model, Xte_t), {"state": {k: v.cpu() for k, v in best_state.items()}}


def run_xgb(i):
    c = CFGS["xgb"][i]
    params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": XDEV, "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(params, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
    bi = int(bst.best_iteration)
    return float(bst.best_score), bi + 1, bst.predict(dte, iteration_range=(0, bi + 1)), {"raw": bytes(bst.save_raw("ubj"))}


# %% [markdown]
# ## Search (validation only; test predictions are stored, scored after the search)

# %%
def schedule():
    a, b = STAGE_N
    s = []
    for i in range(a):
        s += [("xgb", i), ("cnn_conv", i)]
    for i in range(a, b):
        s += [("xgb", i), ("cnn_conv", i)]
    return s


TRIALS, TESTP, BEST_ART = [], {}, {}
for fam, i in schedule():
    if time.time() - T0 + TRIAL_RESERVE_S > TLIM_S:
        print(f"time guard: stopping before {fam} trial {i} at {time.time()-T0:.0f}s", flush=True)
        break
    t1 = time.time()
    if fam == "xgb":
        val, n_it, p, art = run_xgb(i)
    else:
        val, n_it, p, art = run_cnn(fam, i)
    sec = round(time.time() - t1, 1)
    TESTP[(fam, i)] = p
    TRIALS.append({"family": fam, "trial": i, "auroc_val": val, "iters_or_epochs": n_it, "seconds": sec, "config": json.dumps(CFGS[fam][i])})
    if val >= max(t["auroc_val"] for t in TRIALS if t["family"] == fam):
        BEST_ART[fam] = (i, art)
    pd.DataFrame(TRIALS).to_csv(OUT / f"{BIO}_trials_val.csv", index=False)
    print(f"[{time.time()-T0:.0f}s] {fam} #{i}: val {val:.4f} iters/epochs {n_it} ({sec}s)", flush=True)
SEARCH_END = time.time() - T0
print(f"search finished at {SEARCH_END:.0f}s; trials per family:", pd.DataFrame(TRIALS).family.value_counts().to_dict(), flush=True)

# %% [markdown]
# ## Score the test chromosomes once (all trials), then budget curves and equal-budget gaps

# %%
tdf = pd.DataFrame(TRIALS)
for sname, mk in SETS.items():
    tdf[f"auroc_test_{sname}"] = [fast_auc(yt[mk], TESTP[(r.family, r.trial)][mk]) for r in tdf.itertuples()]
tdf.to_csv(OUT / f"{BIO}_trials.csv", index=False)
FAMS = ["xgb", "cnn_conv"]
fam_df = {f: tdf[tdf.family == f].sort_values("trial").reset_index(drop=True) for f in FAMS if (tdf.family == f).any()}
POOL = {f: len(v) for f, v in fam_df.items()}
print("pool sizes", POOL)


def pow2_upto(n):
    out, k = [], 1
    while k <= n:
        out.append(k)
        k *= 2
    return out


rng = np.random.default_rng(99)
CURVE, DRAWS = [], {}
for f, g in fam_df.items():
    val = g.auroc_val.values
    M = len(g)
    perms = np.stack([rng.permutation(M) for _ in range(R_ORD)])
    for N in pow2_upto(M):
        sub = perms[:, :N]
        j = val[sub].argmax(1)
        chosen = sub[np.arange(R_ORD), j]
        DRAWS[(f, N)] = chosen
        bv = val[chosen]
        row = {"family": f, "N": N, "pool": M, "exp_best_val": bv.mean(), "val_p10": np.percentile(bv, 10), "val_p90": np.percentile(bv, 90),
               "mean_seconds_per_trial": g.seconds.mean(), "total_seconds_first_N_observed_order": g.seconds.values[:N].sum()}
        for sname in SETS:
            tv = g[f"auroc_test_{sname}"].values[chosen]
            row[f"exp_test_{sname}"] = tv.mean()
            row[f"test_{sname}_p10"] = np.percentile(tv, 10)
            row[f"test_{sname}_p90"] = np.percentile(tv, 90)
        CURVE.append(row)
cur = pd.DataFrame(CURVE)
cur.to_csv(OUT / f"{BIO}_budget_curves.csv", index=False)

GAPS = []
for cf in ("cnn_conv",):
    if cf not in fam_df or "xgb" not in fam_df:
        continue
    for N in pow2_upto(min(POOL[cf], POOL["xgb"])):
        row = {"cnn_family": cf, "N": N}
        for sname in SETS:
            dg = fam_df[cf][f"auroc_test_{sname}"].values[DRAWS[(cf, N)]] - fam_df["xgb"][f"auroc_test_{sname}"].values[DRAWS[("xgb", N)]]
            row[f"gap_{sname}_mean"] = dg.mean()
            row[f"gap_{sname}_p2.5"] = np.percentile(dg, 2.5)
            row[f"gap_{sname}_p97.5"] = np.percentile(dg, 97.5)
        dv = fam_df[cf].auroc_val.values[DRAWS[(cf, N)]] - fam_df["xgb"].auroc_val.values[DRAWS[("xgb", N)]]
        row["gap_val_mean"] = dv.mean()
        GAPS.append(row)
gaps = pd.DataFrame(GAPS)
gaps.to_csv(OUT / f"{BIO}_gap_curves.csv", index=False)

# observed-order selection at N_MAX with window bootstrap (primary rule)
FINAL, VERDICT = [], {}
if "xgb" in fam_df and len(gaps):
    cnn_fams = [f for f in ("cnn_conv",) if f in fam_df]
    nmax = {f: max(pow2_upto(min(POOL[f], POOL["xgb"]))) for f in cnn_fams}
    brng = np.random.default_rng(7)
    for cf in cnn_fams:
        N = nmax[cf]
        ci, xi = int(np.argmax(fam_df[cf].auroc_val.values[:N])), int(np.argmax(fam_df["xgb"].auroc_val.values[:N]))
        pc, px = TESTP[(cf, ci)], TESTP[("xgb", xi)]
        res = {"cnn_family": cf, "N_MAX": N, "cnn_trial": ci, "xgb_trial": xi, "cnn_val": float(fam_df[cf].auroc_val[ci]), "xgb_val": float(fam_df["xgb"].auroc_val[xi])}
        for sname, mk in SETS.items():
            idx = np.where(mk)[0]
            pt = fast_auc(yt[idx], pc[idx]) - fast_auc(yt[idx], px[idx])
            bs = []
            for _ in range(B_BOOT):
                j = brng.choice(idx, len(idx), replace=True)
                bs.append(fast_auc(yt[j], pc[j]) - fast_auc(yt[j], px[j]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res.update({f"cnn_test_{sname}": float(fast_auc(yt[idx], pc[idx])), f"xgb_test_{sname}": float(fast_auc(yt[idx], px[idx])), f"gap_{sname}": float(pt),
                        f"ci_lo_{sname}": float(lo), f"ci_hi_{sname}": float(hi)})
        res["exp_gap_N1"] = float(gaps[(gaps.cnn_family == cf) & (gaps.N == 1)].gap_gc_cpg_matched_mean.iloc[0])
        res["exp_gap_NMAX"] = float(gaps[(gaps.cnn_family == cf) & (gaps.N == N)].gap_gc_cpg_matched_mean.iloc[0])
        FINAL.append(res)
    fin = pd.DataFrame(FINAL)
    fin.to_csv(OUT / f"{BIO}_final_gap.csv", index=False)
    if len(fin) == 1:
        h0 = bool((fin.ci_lo_gc_cpg_matched > 0).all())
        h1 = bool((fin.ci_lo_gc_cpg_matched <= 0).all() and (fin.exp_gap_NMAX.abs() < fin.exp_gap_N1.abs()).all())
        VERDICT = {"rule_outcome": "H0" if h0 else ("H1" if h1 else "mixed"), "note": f"precommitted rule (cnn_conv only, design choice D4), GC+CpG-matched test AUROC, {BIO}"}
    else:
        VERDICT = {"rule_outcome": "not evaluable (cnn_conv has no completed trials)"}
    print(fin.round(4).to_string(index=False))
    print(VERDICT)
print(cur.round(4).to_string(index=False))
print(gaps.round(4).to_string(index=False))

# save the validation-best model of each family (whole pool, observed order)
for f, (i, art) in BEST_ART.items():
    if f == "xgb":
        (MODELS_DIR / f"{BIO}_xgb_k6_best.ubj").write_bytes(art["raw"])
    else:
        torch.save(art["state"], MODELS_DIR / f"{BIO}_{f}_best.pt")
    json.dump({"trial": i, "config": CFGS[f][i], "family": f}, open(MODELS_DIR / f"{BIO}_{f}_best.json", "w"), indent=1)
json.dump({"mode": MODE, "biosample": BIO, "gpu": GPU_NAME, "device": DEV, "tlim_s": TLIM_S, "pool": POOL, "stage_n": STAGE_N, "cnn_epochs": CNN_EPOCHS, "cnn_patience": CNN_PATIENCE,
           "xgb_cap": XCAP, "xgb_patience": XES, "orders": R_ORD, "bootstrap": B_BOOT, "verdict": VERDICT, "search_end_s": round(SEARCH_END), "runtime_s": round(time.time() - T0),
           "torch": torch.__version__, "xgboost": xgb.__version__, "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())}, open(OUT / f"{BIO}_protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
