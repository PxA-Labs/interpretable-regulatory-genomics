"""Stage 1b (experiment 37): does an LM embedding add information over 6-mers at matched composition? Applies the rule precommitted in docs/research/lm_mixture_plan.md section 5.

Usage: python probe.py BIOSAMPLE MODEL[,MODEL...]        (per biosample; run once per biosample)
       python probe.py --aggregate MODEL[,MODEL...]      (after the three biosample runs; applies the 2-of-3 rule)
Feature sets, same learner (XGBoost, 32 random-search trials, search space and early stopping as in notebook 33, selected on validation AUROC only):
  a = 6-mer frequencies; b = pretrained embedding; c = 6-mer + pretrained embedding; d = GC and CpG o/e only; e = embedding of the random-initialised copy.
Primary metric: test AUROC on the GC+CpG 8x8 matched set. Gain G = AUROC(c) - AUROC(a); control gain = AUROC(b) - AUROC(e). Paired window bootstrap (B=2000, seed 0) for 95% intervals.
Per-model rule: H1 iff the lower 95% bound of G > 0 AND the lower bound of (b - e) > 0, both in at least 2 of 3 biosamples; H0 otherwise.
Reported without a rule: ridge decodability of GC and CpG o/e from each embedding, and unmatched-test AUROC. Test chromosomes are scored once, after selection.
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
SM = os.environ.get("PROBE_TRIALS")  # smoke only: fewer trials, results written under results/smoke_
NT, XCAP, XES, B = int(SM or 32), 1500, 40, 2000
PFX = "results/smoke_" if SM else "results/"

def loguni(rng, lo, hi): return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
def sample_xgb(rng):
    return {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3), "subsample": float(rng.uniform(0.5, 1.0)),
            "colsample_bytree": loguni(rng, 0.05, 0.6), "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
            "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}

def aggregate(models):
    res = {b: jload(hf_hub_download(OUT, f"{PFX}stage1b_{b}.json", repo_type="dataset", token=tokn)) for b in ("tcell", "k562", "gm12878")}
    rows = {}
    for m in models:
        g_ok = sum(res[b][m]["gain_c_minus_a"]["lo"] > 0 for b in res)
        c_ok = sum(res[b][m]["control_b_minus_e"]["lo"] > 0 for b in res)
        rows[m] = {"biosamples_G_lower_bound_above_0": g_ok, "biosamples_control_lower_bound_above_0": c_ok, "verdict": "H1" if (g_ok >= 2 and c_ok >= 2) else "H0",
                   "detail": {b: {"G": res[b][m]["gain_c_minus_a"], "ctrl": res[b][m]["control_b_minus_e"]} for b in res}}
    jdump(rows, "stage1b_verdict.json"); print(json.dumps(rows, indent=1))
    api.upload_file(path_or_fileobj="stage1b_verdict.json", path_in_repo=f"{PFX}stage1b_verdict.json", repo_id=OUT, repo_type="dataset", commit_message="stage 1b verdict")
    sys.exit(0)

if sys.argv[1] == "--aggregate": aggregate(sys.argv[2].split(","))
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
bio, models = sys.argv[1], sys.argv[2].split(",")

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

def search(X, name):
    dtr = xgb.QuantileDMatrix(X[tr], Y[tr], max_bin=128); dva = xgb.QuantileDMatrix(X[va], Y[va], ref=dtr, max_bin=128); dte = xgb.QuantileDMatrix(X[te], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best = (-1, None, None); t0 = time.time()
    for i in range(NT):
        c = sample_xgb(rng)
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        if bst.best_score > best[0]: bi = int(bst.best_iteration) + 1; best = (float(bst.best_score), i, bst.predict(dte, iteration_range=(0, bi)))
    print(f"  {name}: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True)
    return best

def pair_ci(pa, pb):  # paired window bootstrap of AUROC(pb) - AUROC(pa) on the matched test set
    y, a, b = yte[MK], pa[MK], pb[MK]; rng = np.random.default_rng(0); n = len(y); g = []
    for _ in range(B):
        ix = rng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        g.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    g = np.array(g); return {"point": float(fast_auc(y, b) - fast_auc(y, a)), "lo": float(np.percentile(g, 2.5)), "hi": float(np.percentile(g, 97.5))}

def dec(E):  # ridge decodability of GC and CpG o/e: validation picks alpha, test R2
    mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6; Z = (E - mu) / sd; o = {}
    for nm, t in (("gc", gc), ("cpg_oe", oe)):
        bst = max(((a, Ridge(alpha=a).fit(Z[tr], t[tr])) for a in (1, 10, 100, 1000)), key=lambda x: x[1].score(Z[va], t[va]))
        o[nm] = {"alpha": bst[0], "test_r2": float(bst[1].score(Z[te], t[te]))}
    return o

Pa, Pd = search(KM, "a 6mer"), search(CMP, "d gc+cpg")
rep = {"biosample": bio, "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "a_6mer": {"val_auc": Pa[0], "matched_auc": float(fast_auc(yte[MK], Pa[2][MK])), "full_auc": float(fast_auc(yte, Pa[2]))},
       "d_gc_cpg": {"val_auc": Pd[0], "matched_auc": float(fast_auc(yte[MK], Pd[2][MK])), "full_auc": float(fast_auc(yte, Pd[2]))}}
for m in models:
    Ep = np.load(hf_hub_download(OUT, f"{m}_pretrained/{bio}.npy", repo_type="dataset", token=tokn)).astype(np.float32)
    Er = np.load(hf_hub_download(OUT, f"{m}_random/{bio}.npy", repo_type="dataset", token=tokn)).astype(np.float32)
    assert len(Ep) == len(Er) == len(d), (len(Ep), len(Er), len(d))
    Pb, Pc, Pe = search(Ep, f"{m} b emb"), search(np.hstack([KM, Ep]), f"{m} c 6mer+emb"), search(Er, f"{m} e random")
    rep[m] = {"b_emb": {"val_auc": Pb[0], "matched_auc": float(fast_auc(yte[MK], Pb[2][MK])), "full_auc": float(fast_auc(yte, Pb[2]))},
              "c_6mer_emb": {"val_auc": Pc[0], "matched_auc": float(fast_auc(yte[MK], Pc[2][MK])), "full_auc": float(fast_auc(yte, Pc[2]))},
              "e_random": {"val_auc": Pe[0], "matched_auc": float(fast_auc(yte[MK], Pe[2][MK])), "full_auc": float(fast_auc(yte, Pe[2]))},
              "gain_c_minus_a": pair_ci(Pa[2], Pc[2]), "control_b_minus_e": pair_ci(Pe[2], Pb[2]),
              "decodability_pretrained": dec(Ep), "decodability_random": dec(Er)}
    print(m, json.dumps({k: rep[m][k] for k in ("gain_c_minus_a", "control_b_minus_e")}), flush=True)
    jdump(rep, f"stage1b_{bio}.json")
jdump(rep, f"stage1b_{bio}.json")
api.upload_file(path_or_fileobj=f"stage1b_{bio}.json", path_in_repo=f"{PFX}stage1b_{bio}.json", repo_id=OUT, repo_type="dataset", commit_message=f"stage 1b results {bio}")
print("DONE", bio, flush=True)
