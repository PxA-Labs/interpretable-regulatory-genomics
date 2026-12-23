"""Experiment 40: score the cCRE test windows with AlphaGenome and evaluate under the repo protocol.

Precommitted design and rules: docs/research/alphagenome_baseline_plan.md. This script scores and
reports; the aggregate verdict (rules R1-R4) is applied after all biosamples are scored.

Usage: python score.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional row cap (smoke only; never for the full run)
Needs secret ALPHAGENOME_API_KEY. Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: per-window AlphaGenome scores -> PxALabs/irg-alphagenome-scores (private dataset),
as CSV {bio}_scores[_smoke].csv with columns id,label_binary,gc,ag_dnase_mean, plus an XGBoost
6-mer prediction column (xgb6_prob) computed locally for the paired R1 bootstrap.
Primary score: mean predicted DNase over the 1,000 bp window, track selected by the biosample's
ontology term (tcell CL:0000900, k562 EFO:0002067, gm12878 EFO:0002784).
"""
import json, os, subprocess, sys, time

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "alphagenome", "huggingface_hub", "pandas", "numpy", "pyarrow", "xgboost", "scikit-learn", "scipy"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
from huggingface_hub import HfApi
from alphagenome.models import dna_client
from alphagenome.data import genome
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
api = HfApi(token=tokn)
SCORES_REPO = "PxALabs/irg-alphagenome-scores"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
TERMS = {"tcell": "CL:0000900", "k562": "EFO:0002067", "gm12878": "EFO:0002784"}
term = TERMS[bio]
tag = f"{bio}_scores" + ("_smoke" if SMOKE else "")
OUTFILE = f"{tag}.csv"

dna_model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])

d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
te = d[d.split == "test"].reset_index(drop=True)
if SMOKE:
    pos = te[te.label_binary == 1].head(LIMIT // 2)
    neg = te[te.label_binary == 0].head(LIMIT // 2)
    te = pd.concat([pos, neg]).reset_index(drop=True)
print(bio, "scoring", len(te), "test windows with term", term, flush=True)


def score_window(row):
    iv = genome.Interval(chromosome=row.chrom, start=row.start, end=row.end).resize(dna_client.SEQUENCE_LENGTH_1MB)
    for attempt in range(8):
        try:
            out = dna_model.predict_interval(interval=iv, requested_outputs=[dna_client.OutputType.DNASE], ontology_terms=[term])
            dn = out.dnase
            vals = dn.values  # (L, n_tracks)
            if vals.shape[1] == 0:
                raise ValueError("no DNASE track returned for term " + term)
            # track index for our term
            names = dn.metadata["name"].astype(str).tolist() if "name" in dn.metadata else [term] * vals.shape[1]
            if term in names:
                ti = names.index(term)
            else:
                ti = 0
            # window centre within the returned interval
            c = (dn.interval.start + dn.interval.end) // 2
            lo, hi = c - 500, c + 500
            lo_off = max(lo - dn.interval.start, 0)
            hi_off = min(hi - dn.interval.start, vals.shape[0])
            w = vals[lo_off:hi_off, ti]
            return float(np.mean(w)), int(vals.shape[1]), len(names)
        except Exception as e:
            if attempt == 7:
                raise
            wait = min(2 ** attempt * 5, 300)
            print(f"  retry {attempt} after {wait}s: {repr(e)[:120]}", flush=True)
            time.sleep(wait)


t0, done = time.time(), 0
scores = []
for i, row in te.iterrows():
    s, ntracks, nnames = score_window(row)
    scores.append(s)
    done += 1
    if done % 50 == 0:
        el = time.time() - t0
        print(f"{done}/{len(te)} last={s:.4f} rate={done/el*3600:.0f}/h eta={el/done*(len(te)-done)/60:.0f}min", flush=True)
    if done % 2000 == 0:  # periodic checkpoint
        pd.DataFrame({"id": te.id[:done], "label_binary": te.label_binary.values[:done],
                      "gc": te.gc.values[:done], "ag_dnase_mean": scores}).to_csv(OUTFILE, index=False)
        print("checkpoint saved", flush=True)

res_df = pd.DataFrame({"id": te.id, "label_binary": te.label_binary.values,
                       "gc": te.gc.values, "ag_dnase_mean": scores})


# ---------- local tuned 6-mer XGBoost for the paired R1 bootstrap ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in te.sequence])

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

dall = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
XI_all = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in dall.sequence])
KM = kmer_features(XI_all)
Y = dall.label_binary.values.astype(np.int64)
tr, va = (dall.split.values == "train"), (dall.split.values == "val")
ter = pd.Series(dall.split.values == "test").values
te_ids = dall.id.values[ter]
NT, XCAP, XES = (4 if SMOKE else 32), 1500, 40
dtr = xgb.QuantileDMatrix(KM[tr], Y[tr], max_bin=128)
dva = xgb.QuantileDMatrix(KM[va], Y[va], ref=dtr, max_bin=128)
dte = xgb.QuantileDMatrix(KM[ter], ref=dtr, max_bin=128)
rng = np.random.default_rng(2301); best = (-1, None, None)

def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
for i in range(NT):
    c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
         "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
         "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
         "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
    if bst.best_score > best[0]:
        best = (float(bst.best_score), i, bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)))
print("xgb6 baseline: val AUC %.4f (trial %s)" % (best[0], best[1]), flush=True)
xgb_map = dict(zip(te_ids, best[2]))
res_df["xgb6_prob"] = res_df.id.map(xgb_map)
assert res_df.xgb6_prob.notna().all()

res_df.to_csv(OUTFILE, index=False)
api.upload_file(path_or_fileobj=OUTFILE, path_in_repo=OUTFILE, repo_id=SCORES_REPO, repo_type="dataset",
                commit_message=f"alphagenome scores {tag}")
print("uploaded", OUTFILE, "rows", len(res_df), flush=True)
print("DONE", flush=True)
