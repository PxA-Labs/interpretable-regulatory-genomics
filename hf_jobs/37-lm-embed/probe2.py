"""Exploratory follow-up to experiment 37b (NOT precommitted, not part of the stage 1 rule; labelled exploratory in every write-up).
Re-runs the 6-mer (a) and 6-mer+embedding (c) searches with the same seeds and budget as probe.py, adds c_rand = 6-mer + embedding of the random-initialised copy, and computes
paired CLUSTER bootstrap 95% intervals (clusters = 8-mer Jaccard clusters at the primary tau 0.2 from PxALabs/irg-cluster-assignments, resampled among matched-test windows, B=2000):
  G = c - a (does it still hold with related windows resampled together?), and R = c - c_rand (does the pretrained embedding beat a random one, when 6-mers are also present?).
Usage: python probe2.py BIOSAMPLE MODEL[,MODEL...]. Needs HF_TOKEN. Writes results/followup_<biosample>.json to PxALabs/irg-lm-embeddings. GPU XGBoost is not bit-reproducible, so a and c may differ slightly from 37b; both are reported.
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
from sklearn.linear_model import Ridge
from scipy.stats import rankdata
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

Pa = search(KM, "a 6mer")
rep = {"biosample": bio, "exploratory": True, "matched_test_in_pretraining_heldout_intervals": int(HELD.sum()), "heldout_note": "intervals from sequences_human.bed split valid/test; meaningful for HyenaDNA and Caduceus only (Mistral-DNA split not stated)", "n_clusters_matched_test": int(len(ucl)), "a_6mer": {"val_auc": Pa[0], "matched_auc": float(fast_auc(yte[MK], Pa[2][MK]))}}
for m in models:
    Ep = np.load(hf_hub_download(OUT, f"{m}_pretrained/{bio}.npy", repo_type="dataset", token=tokn)).astype(np.float32)
    Er = np.load(hf_hub_download(OUT, f"{m}_random/{bio}.npy", repo_type="dataset", token=tokn)).astype(np.float32)
    assert len(Ep) == len(Er) == len(d)
    Pc, Pr = search(np.hstack([KM, Ep]), f"{m} c 6mer+emb"), search(np.hstack([KM, Er]), f"{m} c_rand 6mer+random emb")
    rep[m] = {"c_6mer_emb": {"val_auc": Pc[0], "matched_auc": float(fast_auc(yte[MK], Pc[2][MK]))}, "c_rand_6mer_random_emb": {"val_auc": Pr[0], "matched_auc": float(fast_auc(yte[MK], Pr[2][MK]))},
              "G_c_minus_a_cluster": cluster_ci(Pa[2], Pc[2]), "G_c_minus_a_window": pair_ci(Pa[2], Pc[2]),
              "R_c_minus_crand_cluster": cluster_ci(Pr[2], Pc[2]), "G_c_minus_a_heldout_intervals_cluster": cluster_ci(Pa[2], Pc[2], HELD) if HELD.sum() > 200 and len(set(yte[MK][HELD])) == 2 else None, "crand_minus_a_cluster": cluster_ci(Pa[2], Pr[2])}
    print(m, json.dumps({k: rep[m][k] for k in rep[m] if k.startswith(("G_", "R_", "crand"))}), flush=True)
    jdump(rep, f"followup_{bio}.json")
api.upload_file(path_or_fileobj=f"followup_{bio}.json", path_in_repo=f"{PFX}followup_{bio}.json", repo_id=OUT, repo_type="dataset", commit_message=f"exploratory follow-up {bio}")
print("DONE", bio, flush=True)
