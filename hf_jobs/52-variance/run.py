"""Experiment 52 (variance decomposition): how much of each headline CNN-vs-XGBoost gap is
init/seed noise?

Precommitted design and rules: docs/research/exp49_53_plans.md section 52.

Usage: python run.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878   LIMIT: optional row cap (smoke only; never for the full run)

Design, per biosample, on the benchmark's GC-matched tables:
  ShallowCNN: the tuned notebook-07 protocol that produced the headline gaps - nf 128, k 15,
    batch 256, RC-flip augmentation, strand-averaged prediction, ReduceLROnPlateau (factor 0.1,
    patience 3), <= 60 epochs, early stopping patience 8 on validation AUROC; learning rate
    selected on validation AUROC over {3e-4, 1e-3, 3e-3} at seed 0, then 10 seeds (0..9) at the
    selected rate (the seed-0 run at that rate is the sweep run, reused).
  XGBoost: tuned 6-mer (grid-42 protocol) - 24-trial validation search on the FULL training set
    (subsample-seed 0), then the best configuration refit on each of 10 subsample seeds:
    a 90% row subsample (rng 1000+s, without replacement) per seed (Bouthillier-style data
    resampling), xgb seed 1000+s. Hyperparameters are fixed across subsample seeds (only the
    data draw varies), so the XGB spread measures the data-resampling component.
  Pairing: gap_i = matched AUROC(CNN seed i) - matched AUROC(XGB subsample seed i), i = 0..9.
  Decomposition: var_init = variance of the 10 CNN matched AUROCs (init noise, same data);
  var_data = variance of the 10 XGB matched AUROCs (data-resampling noise); observed sd of the
  10 paired gaps vs sqrt(var_init + var_data); interval-corrected gap = mean paired gap with a
  window bootstrap (B=2000) on the ensemble-mean predictions (10-seed mean CNN minus 10-seed
  mean XGB), plus the per-seed-pair spread.
  Prior signs (the previously reported headline ShallowCNN-minus-tuned-XGB matched gaps):
  tcell -0.008, k562 -0.004, gm12878 +0.007 (docs/results/xgb_wide.md; xgb_tuned.md had
  -0.006 / -0.000 / +0.012 - same signs where nonzero).
Rule R1: a biosample whose previously reported gap sign is reproduced in >= 9 of 10 seed pairs
= "stable"; a sign flip means the gap is within seed noise and must be reported as such.
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: result JSON -> PxALabs/irg-cim-runs as {pfx}exp52_{bio}.json; the 10 seed-0 CNN model ->
PxALabs/irg-cim-models as {pfx}exp52_{bio}_cnn_seed0.safetensors.
"""
import json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert bio in ("tcell", "k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
NF, KW, BATCH, WD = 128, 15, 256, 0.01
EPOCHS, PATIENCE, PLATEAU_PATIENCE = 60, 8, 3
LR_GRID = [3e-4, 1e-3, 3e-3]
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
XTRIALS = 2 if SMOKE else 24
SUB_FRAC = 0.9
B_BOOT = 2000
PRIOR = {"tcell": {"sign": -1, "xgb_wide_matched": -0.008, "xgb_tuned_matched": -0.006},
         "k562": {"sign": -1, "xgb_wide_matched": -0.004, "xgb_tuned_matched": -0.000},
         "gm12878": {"sign": 1, "xgb_wide_matched": 0.007, "xgb_tuned_matched": 0.012}}
if SMOKE:
    SEEDS, EPOCHS, PATIENCE, LR_GRID = [0, 1, 2], 3, 2, [1e-3]

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy",
                    "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"],
                   capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb

api = HfApi(token=tokn)
T0 = time.time()


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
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
tr_idx, va_idx, te_idx = [np.where(m)[0] for m in (tr, va, te)]
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)

OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class ShallowCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, NF, KW, padding=KW // 2)
        self.fc = nn.Linear(NF, 1)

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


def train_cnn(seed, lr):
    torch.manual_seed(seed); np.random.seed(seed)
    model = ShallowCNN().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=PLATEAU_PATIENCE)
    tri = tr_idx.copy()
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
        pv = predict(model, va_idx)
        auc = fast_auc(Y[va_idx], pv)
        sched.step(auc)
        if auc > best:
            best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE: break
    model.load_state_dict(best_state)
    return model, best


# ---------- CNN: lr sweep at seed 0 (validation-selected), then 10 seeds ----------
sweep = {}
for lr in LR_GRID:
    t0 = time.time()
    _, vauc = train_cnn(0, lr)  # sweep models are discarded; all report seeds are retrained below
    sweep[lr] = {"val_auc": vauc, "seconds": round(time.time() - t0, 1)}
    print(f"cnn sweep lr {lr}: val {vauc:.4f} ({time.time()-T0:.0f}s)", flush=True)
best_lr = max(sweep, key=lambda k: sweep[k]["val_auc"])
print("selected lr:", best_lr, flush=True)
cnn_rows, cnn_models, cnn_pte = {}, None, {}
for seed in SEEDS:
    t0 = time.time()
    m, vauc = train_cnn(seed, best_lr)
    pte = predict(m, te_idx)
    cnn_pte[seed] = pte.astype(np.float32)
    cnn_rows[seed] = {"val_auc": vauc, "full_auc": fast_auc(yte, pte),
                      "matched_auc": fast_auc(yte[MK], pte[MK]),
                      "seconds": round(time.time() - t0, 1)}
    if seed == 0:
        cnn_models = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    print(f"cnn seed {seed}: val {vauc:.4f} matched {cnn_rows[seed]['matched_auc']:.4f} ({time.time()-T0:.0f}s)", flush=True)


# ---------- XGB: 24-trial search (full train), then 10 subsample-seed refits ----------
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


t0 = time.time()
KM = kmer_features(XI)
dtr_full = xgb.QuantileDMatrix(KM[tr_idx], Y[tr_idx], max_bin=128)
dva2 = xgb.QuantileDMatrix(KM[va_idx], Y[va_idx], ref=dtr_full, max_bin=128)
srng = np.random.default_rng(2301); best = (None, None, None)


def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))


for i in range(XTRIALS):
    c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
         "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
         "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
         "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
    if SMOKE:
        c["min_child_weight"] = 1.0  # smoke row counts are below the full-range values
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(p, dtr_full, num_boost_round=1500, evals=[(dva2, "val")], early_stopping_rounds=40, verbose_eval=False)
    if np.isfinite(bst.best_score) and (best[0] is None or bst.best_score > best[0]):
        best = (float(bst.best_score), i, c)
    print(f"  xgb trial {i}: val {bst.best_score:.4f} (best {best[1]}) ({time.time()-T0:.0f}s)", flush=True)
assert best[2] is not None, "no xgb trial produced a finite validation score"
print(f"xgb search: best val {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True)
xgb_rows, xgb_pte = {}, {}
for s in SEEDS:
    t0 = time.time()
    sub = np.random.default_rng(1000 + s).choice(tr_idx, size=max(int(len(tr_idx) * SUB_FRAC), 2), replace=False)
    dtrs = xgb.QuantileDMatrix(KM[sub], Y[sub], max_bin=128)
    dva_s = xgb.QuantileDMatrix(KM[va_idx], Y[va_idx], ref=dtrs, max_bin=128)  # must ref THIS training set
    dte_s = xgb.QuantileDMatrix(KM[te_idx], ref=dtrs, max_bin=128)
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + s, "max_bin": 128, **best[2]}
    bst = xgb.train(p, dtrs, num_boost_round=1500, evals=[(dva_s, "val")], early_stopping_rounds=40, verbose_eval=False)
    pte = bst.predict(dte_s, iteration_range=(0, int(bst.best_iteration) + 1))
    xgb_pte[s] = pte.astype(np.float32)
    xgb_rows[s] = {"val_auc": float(bst.best_score), "full_auc": fast_auc(yte, pte),
                   "matched_auc": fast_auc(yte[MK], pte[MK]), "n_train_rows": int(len(sub)),
                   "seconds": round(time.time() - t0, 1)}
    print(f"xgb subseed {s}: val {bst.best_score:.4f} matched {xgb_rows[s]['matched_auc']:.4f} ({time.time()-T0:.0f}s)", flush=True)

# ---------- gaps, R1 stability, variance decomposition ----------
gaps = {s: cnn_rows[s]["matched_auc"] - xgb_rows[s]["matched_auc"] for s in SEEDS}
gaps_full = {s: cnn_rows[s]["full_auc"] - xgb_rows[s]["full_auc"] for s in SEEDS}
prior_sign = PRIOR[bio]["sign"]
stable_count = sum(1 for s in SEEDS if int(np.sign(gaps[s])) == prior_sign)
cnn_m = np.array([cnn_rows[s]["matched_auc"] for s in SEEDS])
xgb_m = np.array([xgb_rows[s]["matched_auc"] for s in SEEDS])
var_init = float(cnn_m.var(ddof=1))
var_data = float(xgb_m.var(ddof=1))
gap_arr = np.array([gaps[s] for s in SEEDS])
mean_gap = float(gap_arr.mean())
sd_gap = float(gap_arr.std(ddof=1))
# interval-corrected gap: window bootstrap (B=2000) of the ensemble-mean gap
# (10-seed mean CNN predictions minus 10-seed mean XGB predictions) on the matched test set
ens_cnn = np.mean([cnn_pte[s] for s in SEEDS], axis=0)
ens_xgb = np.mean([xgb_pte[s] for s in SEEDS], axis=0)
y_m, pc_m, px_m = yte[MK], ens_cnn[MK], ens_xgb[MK]
ens_point = fast_auc(y_m, pc_m) - fast_auc(y_m, px_m)
brng = np.random.default_rng(0)
boot_win = []
for _ in range(B_BOOT):
    ix = brng.integers(0, len(y_m), len(y_m))
    yy = y_m[ix]
    if yy.min() == yy.max(): continue
    boot_win.append(fast_auc(yy, pc_m[ix]) - fast_auc(yy, px_m[ix]))
# seed-level bootstrap of the mean paired gap (init + data noise on the seed axis)
brng2 = np.random.default_rng(1)
boot_means = [float(gap_arr[brng2.integers(0, len(SEEDS), len(SEEDS))].mean()) for _ in range(B_BOOT)]
res = {"exp": 52, "biosample": bio, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "cnn": {"arch": "ShallowCNN nf128 k15, notebook-07 protocol", "lr_sweep": sweep, "selected_lr": best_lr,
               "seeds": {str(s): cnn_rows[s] for s in SEEDS}},
       "xgb": {"protocol": "grid-42 24-trial search on full train; best config refit on 90% subsamples",
               "best_config": best[2], "best_trial": best[1], "search_val_auc": best[0],
               "subsample_frac": SUB_FRAC, "seeds": {str(s): xgb_rows[s] for s in SEEDS}},
       "gaps": {"matched": {str(s): gaps[s] for s in SEEDS}, "full": {str(s): gaps_full[s] for s in SEEDS},
                "mean_matched": mean_gap, "sd_matched": sd_gap,
                "mean_full": float(np.mean([gaps_full[s] for s in SEEDS]))},
       "decomposition": {"var_init_cnn": var_init, "var_data_xgb": var_data,
                         "sd_combined_predicted": float(np.sqrt(var_init + var_data)),
                         "sd_gap_observed": sd_gap,
                         "note": "var_init = spread over CNN init seeds (same data); var_data = spread over "
                                 "XGB 90% subsample draws (tuned config fixed)"},
       "r1": {"prior_sign": prior_sign, "prior": PRIOR[bio],
              "pairs_matching_prior_sign": int(stable_count), "n_pairs": len(SEEDS),
              "stable": bool(stable_count >= 9),
              "rule": ">= 9 of 10 seed pairs reproduce the previously reported gap sign = stable; "
                      "sign flips = the gap is within seed noise"},
       "interval": {"ensemble_gap_point": float(ens_point),
                    "ensemble_gap_window_boot_lo": float(np.percentile(boot_win, 2.5)),
                    "ensemble_gap_window_boot_hi": float(np.percentile(boot_win, 97.5)),
                    "seed_bootstrap_mean_lo": float(np.percentile(boot_means, 2.5)),
                    "seed_bootstrap_mean_hi": float(np.percentile(boot_means, 97.5)),
                    "note": "ensemble = 10-seed mean CNN vs 10-seed mean XGB on the matched test set; "
                            "window bootstrap covers test sampling, seed bootstrap covers init/data noise"}}
res["runtime_s"] = round(time.time() - T0, 1)
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp52_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp52 {bio} results")
save_file({k: v.contiguous() for k, v in cnn_models.items()}, "cnn0.safetensors")
api.upload_file(path_or_fileobj="cnn0.safetensors", path_in_repo=f"{PFX}exp52_{bio}_cnn_seed0.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp52 {bio} cnn seed0")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
