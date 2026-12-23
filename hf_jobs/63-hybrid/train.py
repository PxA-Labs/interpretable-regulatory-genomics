"""Experiment 63 (hybrid): XGBoost on [6-mer features | CIM z-features] vs 6-mer alone.

Precommitted design and rules: docs/research/exp54_63_plans.md section 63. This script trains both
arms for one (biosample, seed) and reports; the aggregate R1 verdict (>= 2 of 3 biosamples
bootstrap-positive) is read from the nine result JSONs offline.

Usage: python train.py BIOSAMPLE SEED [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      SEED: 0 | 1 | 2
  LIMIT: optional per-split row cap (smoke only; never for the full run)

Arms (both 24-trial validation searches, the exp 39/42 protocol, identical hyperparameter draws
per trial via rng(2301) so the arms differ only in features):
  kmer   : tuned 6-mer XGBoost on the 4096 normalized 6-mer counts alone;
  hybrid : the same search on [6-mer | CIM z-features] (4096 + 128 = 4224 features).
The CIM z-features come from exp 39's {bio}_full_seed{SEED} model (downloaded from
PxALabs/irg-cim-models with its meta; seed-matched to this run's seed): the 128
composition-standardised motif-max features z = (max - mean)/std of the exp 39 CIM, computed for
every window of this biosample. R1: paired window bootstrap (B=2000, rng 0) of
AUROC(hybrid) - AUROC(kmer) on the matched test set (GC x CpG 8x8, mseed 0); the JSON carries both
arms' matched predictions for offline pairing/re-analysis. exp 39's xgb6 baseline (seed 0 only)
and the source CIM's own matched AUROC are recorded for context.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: exp63_{bio}_seed{n}.json -> PxALabs/irg-cim-runs (no model upload: the searched XGBoost
models are reproducible from the recorded per-trial configs and predictions; the CIM is exp 39's).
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
bio, seed_s = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
SEED = int(seed_s)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
NT, XCAP, XES, BOOT = (2, 1500, 40, 100) if SMOKE else (24, 1500, 40, 2000)
N_MOTIFS, WIDTH, N_SEEDED = 128, 19, 64
api = HfApi(token=tokn)
torch.manual_seed(SEED); np.random.seed(SEED)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data (helpers verbatim from the templates) ----------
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
print(bio, "seed", SEED, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a.astype(np.int64)).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- exp 39 CIM (seed-matched) -> z-features for every window ----------
mpath = hf_hub_download(MODELS_REPO, f"{bio}_full_seed{SEED}.safetensors", token=tokn)
jpath = hf_hub_download(MODELS_REPO, f"{bio}_full_seed{SEED}_meta.json", token=tokn)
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
print("z-features from exp 39", bio, "seed", SEED, "->", Z.shape, flush=True)


# ---------- 6-mer features ----------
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


KM = kmer_features(XI)
KMZ = np.empty((len(XI), KM.shape[1] + N_MOTIFS), dtype=np.float32)
KMZ[:, :KM.shape[1]] = KM
KMZ[:, KM.shape[1]:] = Z
del Z

# ---------- the two arms (identical trial draws; differ only in features) ----------
def xgb_search(F, tag):
    dtr = xgb.QuantileDMatrix(F[tr], Y[tr], max_bin=128)
    dva = xgb.QuantileDMatrix(F[va], Y[va], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(F[te], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best = (-1, None, None, []); t0 = time.time()

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
    for i in range(NT):
        c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
             "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
             "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
             "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        best[3].append(float(bst.best_score))
        if bst.best_score > best[0]:
            best = (float(bst.best_score), {"trial": i, **c, "best_iteration": int(bst.best_iteration)},
                    bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)), best[3])
    print(f"xgb {tag}: best val {best[0]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return best


v_kmer, cfg_kmer, p_kmer, vals_kmer = xgb_search(KM, "kmer")
del KM
v_hyb, cfg_hyb, p_hyb, vals_hyb = xgb_search(KMZ, "hybrid")
del KMZ

# ---------- evaluation + R1 paired bootstrap on the matched test set ----------
res = {"biosample": bio, "seed": SEED, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "kmer": {"val_auc": v_kmer, "config": cfg_kmer, "trial_val_aucs": vals_kmer,
                "full_auc": fast_auc(yte, p_kmer), "matched_auc": fast_auc(yte[MK], p_kmer[MK])},
       "hybrid": {"val_auc": v_hyb, "config": cfg_hyb, "trial_val_aucs": vals_hyb,
                  "full_auc": fast_auc(yte, p_hyb), "matched_auc": fast_auc(yte[MK], p_hyb[MK])},
       "cim_source": {"exp39_meta": {k: meta[k] for k in ("biosample", "variant", "seed", "rank")}}}
for arm in ("kmer", "hybrid"):
    res[arm]["full_minus_matched_gap"] = res[arm]["full_auc"] - res[arm]["matched_auc"]
y, a, b = yte[MK], p_kmer[MK], p_hyb[MK]
brng = np.random.default_rng(0); n = len(y); gaps = []
for _ in range(BOOT):
    ix = brng.integers(0, n, n); yy = y[ix]
    if yy.min() == yy.max(): continue
    gaps.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
gaps = np.array(gaps)
res["r1_hybrid_minus_kmer_matched"] = {"point": fast_auc(y, b) - fast_auc(y, a),
                                       "lo": float(np.percentile(gaps, 2.5)), "hi": float(np.percentile(gaps, 97.5))}
# context: exp 39's own numbers for this biosample/seed
try:
    p39 = hf_hub_download(RUNS_REPO, f"{bio}_full_seed{SEED}.json", repo_type="dataset", token=tokn)
    r39 = json.load(open(p39))
    res["exp39_cim_matched_auc"] = r39.get("matched_auc")
    if "xgb6_baseline" in r39:
        res["exp39_xgb6_baseline_matched_auc"] = r39["xgb6_baseline"].get("matched_auc")
except Exception as e:
    res["exp39_error"] = str(e)[:200]
# matched predictions of both arms for offline pairing/re-analysis
res["pred_matched"] = {"start": d.start.values[te][MK].astype(int).tolist(),
                       "y": y.astype(int).tolist(),
                       "p_kmer": [round(float(x), 6) for x in a],
                       "p_hybrid": [round(float(x), 6) for x in b]}

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp63_{bio}_seed{SEED}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp63 {bio} seed{SEED} hybrid results")
print(json.dumps({k: v for k, v in res.items() if k != "pred_matched"}, indent=1), flush=True)
print("DONE", flush=True)
