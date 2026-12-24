"""Experiment 68 (seed ensembles): does the 10-seed ShallowCNN ensemble beat (a) the best
single seed and (b) the tuned 6-mer XGBoost at matched composition, and what is its invariance
gap?

Precommitted design and rules: docs/research/exp68_plan.md.

Usage: python train.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878   LIMIT: optional row cap (smoke only; never for the full run)

Design, per biosample, on the benchmark's GC-matched tables:
  ShallowCNN: the notebook-07 protocol exactly as exp 52 ran it - nf 128, k 15, batch 256,
    RC-flip augmentation, strand-averaged prediction, AdamW wd 0.01, ReduceLROnPlateau (factor
    0.1, patience 3), <= 60 epochs, early stopping patience 8 on validation AUROC; learning rate
    FIXED at 0.003 (exp 52's validation-selected rate for all three biosamples, no sweep);
    seeds 0..9.
  Ensemble: arithmetic mean of the 10 seeds' per-window test probabilities.
  XGBoost: tuned 6-mer (grid-42 protocol as in exp 52/63) - 32-trial validation search on the
    FULL training set (rng 2301, identical draws); the best trial's model (early-stopped on
    validation) IS the tuned XGBoost; no subsample-seed refits (not needed for this question).
  Per-window test probabilities: unlike exp 52 (aggregates only), every CNN seed's full-test
    probability vector plus the XGB's are saved in the output JSON (rounded to 6 dp) with window
    ids (chrom, start), labels and the matched flag, so the ensemble, the bootstraps and any
    re-pairing can be recomputed offline.
  R1: paired window bootstrap (B=2000, rng 0) of AUROC(ensemble) - AUROC(best single seed) on the
    matched test set (GC x CpG 8x8, mseed 0); best single seed = argmax matched test AUROC over
    the 10 seeds (oracle selection on the evaluation set - biases against the ensemble, so the
    rule is conservative). Lower bound (2.5th pct) > 0 in >= 2 of 3 biosamples = pass (aggregate
    read offline from the three JSONs). R2: same bar for ensemble minus tuned XGBoost.
  R3 (reported, no rule): the ensemble's full-minus-matched gap vs the 10 single seeds' gaps, plus
    a secondary ensemble-vs-validation-best-seed bootstrap (honest seed selection).

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: result JSON -> PxALabs/irg-cim-runs as {pfx}exp68_{bio}.json. No model upload: exp 52
already archived the seed-0 CNN weights, and the per-window probabilities make the ensemble and
all comparisons recomputable offline.
"""
import json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
RUNS_REPO = "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert bio in ("tcell", "k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
NF, KW, BATCH, WD = 128, 15, 256, 0.01
EPOCHS, PATIENCE, PLATEAU_PATIENCE = 60, 8, 3
LR = 3e-3  # fixed: exp 52's validation-selected rate for tcell/k562/gm12878 alike
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
XTRIALS = 2 if SMOKE else 32
B_BOOT = 2000
if SMOKE:
    SEEDS, EPOCHS, PATIENCE = [0, 1, 2], 3, 2

for _att in range(3):  # transient PyPI read timeouts happen on the cluster
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy",
                        "torch", "xgboost", "pyarrow", "scikit-learn", "scipy"], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0: break
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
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
print(bio, "smoke" if SMOKE else "full", "train", tr.sum(), "val", va.sum(), "test", te.sum(),
      "matched", MK.sum(), flush=True)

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


# ---------- 10 CNN seeds (lr fixed at exp 52's selected 0.003), per-window test probs kept ----------
cnn_rows, cnn_pte = {}, {}
for seed in SEEDS:
    t0 = time.time()
    m, vauc = train_cnn(seed, LR)
    pte = predict(m, te_idx)
    cnn_pte[seed] = pte.astype(np.float32)
    cnn_rows[seed] = {"val_auc": vauc, "full_auc": fast_auc(yte, pte),
                      "matched_auc": fast_auc(yte[MK], pte[MK]), "seconds": round(time.time() - t0, 1)}
    cnn_rows[seed]["full_minus_matched_gap"] = cnn_rows[seed]["full_auc"] - cnn_rows[seed]["matched_auc"]
    print(f"cnn seed {seed}: val {vauc:.4f} matched {cnn_rows[seed]['matched_auc']:.4f} "
          f"full {cnn_rows[seed]['full_auc']:.4f} ({time.time()-T0:.0f}s)", flush=True)

ens = np.mean([cnn_pte[s] for s in SEEDS], axis=0)  # arithmetic mean of per-window probabilities
ens_matched, ens_full = fast_auc(yte[MK], ens[MK]), fast_auc(yte, ens)
best_m_seed = max(SEEDS, key=lambda s: cnn_rows[s]["matched_auc"])  # oracle best (R1, conservative)
best_v_seed = max(SEEDS, key=lambda s: cnn_rows[s]["val_auc"])      # honest deployable choice
print(f"ensemble: matched {ens_matched:.4f} full {ens_full:.4f} | best seed(m) {best_m_seed} "
      f"{cnn_rows[best_m_seed]['matched_auc']:.4f} | best seed(v) {best_v_seed} "
      f"matched {cnn_rows[best_v_seed]['matched_auc']:.4f} ({time.time()-T0:.0f}s)", flush=True)


# ---------- tuned 6-mer XGBoost: 32-trial search on the FULL training set ----------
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
dva = xgb.QuantileDMatrix(KM[va_idx], Y[va_idx], ref=dtr_full, max_bin=128)
dte = xgb.QuantileDMatrix(KM[te_idx], ref=dtr_full, max_bin=128)
srng = np.random.default_rng(2301)
best = {"val": None, "trial": None, "config": None, "best_iter": None, "pte": None, "vals": []}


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
    bst = xgb.train(p, dtr_full, num_boost_round=1500, evals=[(dva, "val")],
                    early_stopping_rounds=40, verbose_eval=False)
    best["vals"].append(float(bst.best_score))
    if np.isfinite(bst.best_score) and (best["val"] is None or bst.best_score > best["val"]):
        best = {"val": float(bst.best_score), "trial": i, "config": c,
                "best_iter": int(bst.best_iteration),
                "pte": bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)),
                "vals": best["vals"]}
    print(f"  xgb trial {i}: val {bst.best_score:.4f} (best {best['trial']}) ({time.time()-T0:.0f}s)", flush=True)
assert best["config"] is not None, "no xgb trial produced a finite validation score"
print(f"xgb search: best val {best['val']:.4f} (trial {best['trial']}) in {time.time()-t0:.0f}s", flush=True)
xgb_pte = best["pte"].astype(np.float32)
xgb_matched, xgb_full = fast_auc(yte[MK], xgb_pte[MK]), fast_auc(yte, xgb_pte)
print(f"xgb tuned: matched {xgb_matched:.4f} full {xgb_full:.4f}", flush=True)
del KM, dtr_full, dva, dte


# ---------- paired window bootstraps on the matched test set (B=2000, rng 0) ----------
def paired_boot(y, pa, pb, b=B_BOOT, seed=0):
    point = fast_auc(y, pa) - fast_auc(y, pb)
    brng = np.random.default_rng(seed); n = len(y); boots = []
    for _ in range(b):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        boots.append(fast_auc(yy, pa[ix]) - fast_auc(yy, pb[ix]))
    boots = np.array(boots)
    return {"point": float(point), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "b": int(len(boots)), "rng_seed": seed,
            "lo_gt_0": bool(np.percentile(boots, 2.5) > 0)}


y_m = yte[MK]
bs_best = paired_boot(y_m, ens[MK], cnn_pte[best_m_seed][MK])
bs_valbest = paired_boot(y_m, ens[MK], cnn_pte[best_v_seed][MK])
bs_xgb = paired_boot(y_m, ens[MK], xgb_pte[MK])
print("boot ens-bestseed", bs_best, flush=True)
print("boot ens-valbest", bs_valbest, flush=True)
print("boot ens-xgb", bs_xgb, flush=True)

# ---------- results ----------
seed_gaps = {s: cnn_rows[s]["full_minus_matched_gap"] for s in SEEDS}
res = {"exp": 68, "biosample": bio, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "cnn": {"arch": "ShallowCNN nf128 k15, notebook-07 protocol", "lr": LR,
               "lr_source": "fixed at exp 52's validation-selected rate for all three biosamples (no sweep)",
               "seeds": {str(s): cnn_rows[s] for s in SEEDS}},
       "ensemble": {"definition": "arithmetic mean of the 10 seeds' per-window test probabilities",
                    "matched_auc": ens_matched, "full_auc": ens_full,
                    "full_minus_matched_gap": ens_full - ens_matched},
       "best_single_seed": {"matched_seed": str(best_m_seed), "matched_auc": cnn_rows[best_m_seed]["matched_auc"],
                            "val_seed": str(best_v_seed), "val_auc": cnn_rows[best_v_seed]["val_auc"],
                            "val_seed_matched_auc": cnn_rows[best_v_seed]["matched_auc"]},
       "xgb": {"protocol": "grid-42 32-trial validation search on full train (rng 2301); "
                           "best trial's model, early-stopped on validation",
               "best_config": best["config"], "best_trial": best["trial"], "best_iteration": best["best_iter"],
               "search_val_auc": best["val"], "trial_val_aucs": best["vals"],
               "full_auc": xgb_full, "matched_auc": xgb_matched,
               "full_minus_matched_gap": xgb_full - xgb_matched},
       "bootstraps": {"ensemble_minus_best_seed_matched": {**bs_best,
                       "note": "R1: best seed = argmax matched test AUROC (oracle, conservative)"},
                      "ensemble_minus_val_best_seed_matched": {**bs_valbest,
                       "note": "secondary: honest seed selection on validation AUROC"},
                      "ensemble_minus_xgb_matched": {**bs_xgb, "note": "R2"}},
       "r3_invariance": {"ensemble_gap": ens_full - ens_matched,
                         "single_seed_gaps": {str(s): float(seed_gaps[s]) for s in SEEDS},
                         "single_seed_gap_mean": float(np.mean(list(seed_gaps.values()))),
                         "single_seed_gap_min": float(np.min(list(seed_gaps.values()))),
                         "single_seed_gap_max": float(np.max(list(seed_gaps.values())))},
       "per_window_test_probs": {
           "chrom": [str(c) for c in d.chrom.values[te]],
           "start": d.start.values[te].astype(int).tolist(),
           "y": yte.astype(int).tolist(),
           "matched": MK.astype(np.uint8).tolist(),
           "ensemble": [round(float(x), 6) for x in ens],
           "cnn_seeds": {str(s): [round(float(x), 6) for x in cnn_pte[s]] for s in SEEDS},
           "xgb": [round(float(x), 6) for x in xgb_pte]},
       }
res["runtime_s"] = round(time.time() - T0, 1)
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp68_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp68 {bio} seed-ensemble results")
print(json.dumps({k: v for k, v in res.items() if k != "per_window_test_probs"}, indent=1), flush=True)
print("DONE", flush=True)
