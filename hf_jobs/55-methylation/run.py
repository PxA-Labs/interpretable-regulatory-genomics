"""Experiment 55 (methylation-conditioned matching).

Precommitted design and rules: docs/research/exp54_63_plans.md #55. This script re-scores the
published models and reports; the aggregate verdict (H1 across biosamples) is applied after runs.

Question: does the residual matched-set signal survive matching on CpG methylation as a third axis?
Biosamples: k562 and gm12878 only. DEVIATION (reported): run 28 verified no T-cell WGBS
(docs/data/w43_sources.md: "No T-cell WGBS ... was looked up"), so the plan's ">= 2 of 3 biosamples"
rule is assessed on the two biosamples with verified data.

WGBS (run 28's accessions, re-verified against the ENCODE REST API on 2026-12-23; md5s pinned,
abort on mismatch):
  k562    ENCSR765JPC: ENCFF660IHA (md5 b942bcb20f7c8f969f57d5f6c4ea8ac3), ENCFF328NMN (4675320ae32ea166ad4de06b37220542)
  gm12878 ENCSR890UQO: ENCFF570TIL (md5 024581714bc2289e08faedd2e335f3e8), ENCFF614QHA (c21abade0e713685807dadd863f9e49f)
Files are gemBS "methylation state at CpG" bed9+ (2 replicates pooled, strands separate lines):
columns chrom, start, end, name, score, strand, thickStart, thickEnd, colour, coverage (idx 9),
percent methylated (idx 10, 0-100). Per-window mean methylation M = sum(pct*cov) / (100*sum(cov))
over all CpG calls whose C position falls in the window, both replicates pooled (run 28 protocol).
A window is methylation-valid if sum(cov) >= 10 reads and >= 3 calls (run 28's reporting rule).

Models re-derived from saved weights ("as in exp 42/45 protocols" - load published models, predict
on test windows): tuned 6-mer XGBoost (PxALabs/irg-tuning-budget, 1 model), ShallowCNN seeds 0-2
(PxALabs/irg-cnn-baselines, seed-averaged), CIM seeds 0-2 (PxALabs/irg-cim-models exp-39 fleet,
seed-averaged). AUROCs on: full test, standard 8x8 GC x CpG o/e matched (published reference),
6x6 double (GC x CpG, same 6-bin edges as the triple, valid-M windows only), and 6x6x6 triple
(GC x CpG o/e x methylation). R1 (reported): double-vs-triple AUROC deltas per model with a
window bootstrap (1000 draws); H1 flavour: family keeps >= 90% of its double-matched AUROC.

Usage: python run.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: k562 | gm12878    LIMIT: optional per-split row cap (smoke only)
Input mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: exp55_{bio}.json and {bio}_exp55_meth.parquet -> PxALabs/irg-cim-runs.
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas",
                    "numpy<2", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"],
                   capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
RUNS_REPO = "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
if bio == "tcell":
    raise SystemExit("tcell has no verified WGBS accession (run 28 / docs/data/w43_sources.md); "
                    "exp 55 runs k562 and gm12878 only. This skip is a reported deviation.")
assert bio in ("k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
api = HfApi(token=tokn)
TEST_CHROMS = ["chr19", "chr20", "chr21", "chr22"]
WGBS = {
    "k562": [("ENCFF660IHA", "b942bcb20f7c8f969f57d5f6c4ea8ac3"), ("ENCFF328NMN", "4675320ae32ea166ad4de06b37220542")],
    "gm12878": [("ENCFF570TIL", "024581714bc2289e08faedd2e335f3e8"), ("ENCFF614QHA", "c21abade0e713685807dadd863f9e49f")],
}


def jdump(o, p):
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1)


def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = len(s)
        c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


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


def triple_mask(gcv, oev, mv, y, nb=6, mseed=0):
    """GC x CpG o/e x methylation matching, same construction as matched_mask (6x6x6)."""
    rng = np.random.default_rng(mseed)
    qs = np.linspace(0, 1, nb + 1)[1:-1]
    gb = np.digitize(gcv, np.quantile(gcv, qs))
    ob = np.digitize(oev, np.quantile(oev, qs))
    mb = np.digitize(mv, np.quantile(mv, qs))
    keep = np.zeros(len(y), dtype=bool)
    for g in range(nb):
        for o in range(nb):
            for m in range(nb):
                cell = (gb == g) & (ob == o) & (mb == m)
                pi, ni = np.where(cell & (y == 1))[0], np.where(cell & (y == 0))[0]
                n = min(len(pi), len(ni))
                if n:
                    keep[rng.choice(pi, n, replace=False)] = True
                    keep[rng.choice(ni, n, replace=False)] = True
    return keep


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- data ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i

d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
seqs = d.sequence.tolist()
Y = d.label_binary.values.astype(np.int64)
tr, te = (d.split.values == "train"), (d.split.values == "test")
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
gc = d.gc.values.astype(np.float32)
oe = cpg_oe(seqs)
yte = Y[te]
gcte, oete = gc[te], oe[te]
print(bio, "test", te.sum(), "test pos", int(yte.sum()), flush=True)


# ---------- per-window methylation ----------
def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def fetch_wgbs(acc, want_md5):
    path = f"/tmp/{acc}.bed.gz"
    if not (os.path.exists(path) and md5sum(path) == want_md5):
        url = f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz"
        print(f"{acc}: downloading {url}", flush=True)
        urllib.request.urlretrieve(url, path)
        got = md5sum(path)
        if got != want_md5:
            raise SystemExit(f"MD5 MISMATCH for {acc}: expected {want_md5}, got {got} - aborting")
    print(f"{acc}: md5 ok", flush=True)
    return path


t0 = time.time()
te_idx = np.where(te)[0]
te_chrom, te_start, te_end = d.chrom.values[te], d.start.values[te], d.end.values[te]
cov_sum = np.zeros(len(te_idx), dtype=np.float64)
meth_wsum = np.zeros(len(te_idx), dtype=np.float64)
n_calls = np.zeros(len(te_idx), dtype=np.int64)
for acc, md5w in WGBS[bio]:
    p = fetch_wgbs(acc, md5w)
    # pre-filter to test chromosomes with awk (files have ~104M lines; awk keeps this fast)
    filt = f"/tmp/{acc}_testchroms.tsv.gz"
    cmd = (f"zcat {p} | awk -F'\\t' 'BEGIN{{OFS=\"\\t\"}} "
           f"$1==\"chr19\"||$1==\"chr20\"||$1==\"chr21\"||$1==\"chr22\" {{print $1,$2,$10,$11}}' | gzip > {filt}")
    rr = subprocess.run(["bash", "-c", cmd])
    assert rr.returncode == 0, f"awk filter failed for {acc}"
    calls = pd.read_csv(filt, sep="\t", header=None, names=["chrom", "pos", "cov", "pct"],
                        dtype={"chrom": str, "pos": np.int64, "cov": np.float64, "pct": np.float64})
    print(f"{acc}: {len(calls):,} CpG calls on test chromosomes", flush=True)
    assert calls.pct.between(0, 100).all(), "percent methylated outside [0,100] - column layout changed?"
    for ch in TEST_CHROMS:
        wsel = np.where(te_chrom == ch)[0]
        csel = calls.chrom.values == ch
        if not (wsel.size and csel.size):
            continue
        wstarts, wends = te_start[wsel], te_end[wsel]
        cpos = calls.pos.values[csel]
        ccov = calls["cov"].values[csel]
        cpct = calls["pct"].values[csel]
        order = np.argsort(cpos, kind="stable")
        cpos, ccov, cpct = cpos[order], ccov[order], cpct[order]
        lo = np.searchsorted(cpos, wstarts, "left")
        hi = np.searchsorted(cpos, wends, "left")
        cov_sum[wsel] += np.array([ccov[a:b].sum() for a, b in zip(lo, hi)])
        meth_wsum[wsel] += np.array([(cpct[a:b] * ccov[a:b]).sum() for a, b in zip(lo, hi)])
        n_calls[wsel] += (hi - lo)
    os.remove(filt)
print(f"WGBS parsed in {time.time()-t0:.0f}s", flush=True)

with np.errstate(invalid="ignore", divide="ignore"):
    M = np.where(cov_sum > 0, meth_wsum / (100.0 * np.maximum(cov_sum, 1e-9)), np.nan)
valid = (cov_sum >= 10) & (n_calls >= 3)
print(f"methylation-valid test windows: {valid.sum()}/{len(valid)} "
      f"({100*valid.mean():.1f}%); run 28 reported 98.7/98.8%", flush=True)
print(f"mean M: positives {np.nanmean(M[yte==1]):.3f} vs negatives {np.nanmean(M[yte==0]):.3f} "
      f"(raw class means, cf. run 28: k562 PLS 0.050 / background 0.348; gm12878 0.064 / 0.523)", flush=True)

Mfull = np.full(len(d), np.nan, dtype=np.float32)
Mfull[te_idx] = np.where(valid, M, np.nan).astype(np.float32)

# ---------- matched subsets ----------
MK8 = matched_mask(gcte, oete, yte)  # published 8x8 reference (all test windows)
pool = valid.copy()  # valid-M windows only, for both 6x6 arms (isolates the methylation axis)
poolix = np.where(pool)[0]
MKd = np.zeros(len(yte), dtype=bool)
MKd[poolix[matched_mask(gcte[pool], oete[pool], yte[pool])]] = True
MKt = np.zeros(len(yte), dtype=bool)
MKt[poolix[triple_mask(gcte[pool], oete[pool], M[pool], yte[pool])]] = True
print(f"matched: 8x8 {MK8.sum()} | 6x6 double {MKd.sum()} | 6x6x6 triple {MKt.sum()}", flush=True)


# ---------- models from saved weights ----------
class ShallowCNN(nn.Module):  # PxALabs/irg-cnn-baselines model_def.py (notebook 07 architecture)
    def __init__(self, n_filters=128, k=15):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        return self.fc(self.drop(F.relu(self.conv(x)).amax(-1))).squeeze(-1)


def rc_onehot(x):
    return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class CIM(nn.Module):  # src/models/motif_syntax.py, exp-39 fleet
    def __init__(self, n_motifs=128, width=19, rank=8):
        super().__init__()
        self.motif = nn.Conv1d(4, n_motifs, width, bias=True)
        self.w = nn.Parameter(torch.zeros(n_motifs))
        self.a = nn.Parameter(torch.zeros(rank, n_motifs) * 0.01)
        self.bv = nn.Parameter(torch.zeros(rank, n_motifs) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    def features(self, x):
        s = self.motif(x)
        s_rc = self.motif(rc_onehot(x)).flip(dims=[2])
        s = torch.maximum(s, s_rc)
        mx = s.max(dim=2).values
        return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)

    def forward(self, x):
        z = self.features(x)
        lin = z @ self.w
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)
        return self.bias + lin + pair


OH = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


@torch.no_grad()
def cnn_predict(model, X, rows, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        xb = onehot(X[rows[i:i + bs]]).cuda()
        p1 = torch.sigmoid(model(xb))
        xr = xb[:, [3, 2, 1, 0], :].flip(dims=[2])
        out.append((0.5 * (p1 + torch.sigmoid(model(xr)))).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def cim_predict(model, X, rows, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        xb = onehot(X[rows[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc_onehot(xb)))).cpu())
    return torch.cat(out).numpy()


def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64)
        n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]
            ok &= seg < 4
            idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


t0 = time.time()
preds = {}
from safetensors.torch import load_file

# tuned 6-mer XGBoost (single published model)
xgb_path = hf_hub_download("PxALabs/irg-tuning-budget", f"models/{bio}_xgb_k6_best.ubj", repo_type="model")
booster = xgb.Booster()
booster.load_model(xgb_path)
KMte = kmer_features(XI[te_idx])
preds["xgb6"] = booster.predict(xgb.DMatrix(KMte))
del KMte

# ShallowCNN seeds 0-2 (notebook-07 architecture), seed-averaged
ps = []
for seed in (0, 1, 2):
    wpath = hf_hub_download("PxALabs/irg-cnn-baselines", f"weights/{bio}/shallow_cnn/seed{seed}.safetensors", repo_type="model")
    m = ShallowCNN().cuda()
    m.load_state_dict(load_file(wpath))
    ps.append(cnn_predict(m, XI, te_idx))
    del m
    torch.cuda.empty_cache()
preds["shallow_cnn"] = np.mean(ps, axis=0)

# CIM exp-39 fleet seeds 0-2, seed-averaged
ps = []
for seed in (0, 1, 2):
    wpath = hf_hub_download("PxALabs/irg-cim-models", f"{bio}_full_seed{seed}.safetensors", repo_type="model")
    mpath = hf_hub_download("PxALabs/irg-cim-models", f"{bio}_full_seed{seed}_meta.json", repo_type="model")
    meta = json.load(open(mpath))
    m = CIM(n_motifs=meta["n_motifs"], width=meta["width"], rank=meta["rank"]).cuda()
    sd = load_file(wpath)
    sd.pop("seed_anchor", None)  # training-only anchor buffer; not needed for inference
    m.load_state_dict(sd)
    ps.append(cim_predict(m, XI, te_idx))
    del m
    torch.cuda.empty_cache()
preds["cim"] = np.mean(ps, axis=0)
print(f"model inference in {time.time()-t0:.0f}s", flush=True)

# ---------- AUROCs ----------
res = {"biosample": bio, "smoke": SMOKE, "deviation": "tcell skipped: no verified WGBS accession (run 28)",
       "n": {"test": int(te.sum()), "test_pos": int(yte.sum()), "meth_valid": int(valid.sum()),
             "matched_8x8": int(MK8.sum()), "matched_6x6_double": int(MKd.sum()), "matched_6x6x6_triple": int(MKt.sum())},
       "methylation": {"mean_M_pos_raw": float(np.nanmean(M[yte == 1])), "mean_M_neg_raw": float(np.nanmean(M[yte == 0])),
                       "mean_M_pos_matched8x8": float(np.nanmean(M[MK8][yte[MK8] == 1])),
                       "mean_M_neg_matched8x8": float(np.nanmean(M[MK8][yte[MK8] == 0])),
                       "median_cov_per_window": float(np.median(cov_sum)), "median_calls_per_window": float(np.median(n_calls))},
       "models": {}}

for name, pp in preds.items():
    a_full = fast_auc(yte, pp)
    a_m8 = fast_auc(yte[MK8], pp[MK8])
    a_md = fast_auc(yte[MKd], pp[MKd])
    a_mt = fast_auc(yte[MKt], pp[MKt])
    # paired window bootstrap (1000 draws) of the double-vs-triple delta: resample the valid-M
    # pool and recompute each arm's AUROC on the resample restricted to that arm's subset
    poolix = np.where(pool)[0]
    yv, pv, dv, tv = yte[poolix], pp[poolix], MKd[poolix], MKt[poolix]
    rng = np.random.default_rng(0)
    deltas = []
    n = len(yv)
    for _ in range(1000):
        ix = rng.integers(0, n, n)
        yd, pd_, dd, td = yv[ix], pv[ix], dv[ix], tv[ix]
        if dd.sum() == 0 or td.sum() == 0:
            continue
        if yd[dd].min() == yd[dd].max() or yd[td].min() == yd[td].max():
            continue
        deltas.append(fast_auc(yd[dd], pd_[dd]) - fast_auc(yd[td], pd_[td]))
    deltas = np.array(deltas)
    res["models"][name] = {
        "full_auc": a_full, "matched_auc_8x8": a_m8, "matched_auc_6x6_double": a_md,
        "matched_auc_6x6x6_triple": a_mt,
        "delta_double_minus_triple": float(a_md - a_mt),
        "delta_ci": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "keeps_90pct_of_double": bool(a_mt >= 0.9 * a_md),
        "keeps_90pct_of_8x8": bool(a_mt >= 0.9 * a_m8),
    }
    print(f"{name}: full {a_full:.4f} | 8x8 {a_m8:.4f} | 6x6 {a_md:.4f} | 6x6x6 {a_mt:.4f} | "
          f"delta {a_md-a_mt:+.4f} keeps90 {res['models'][name]['keeps_90pct_of_double']}", flush=True)
    # sanity: loaded models must reproduce published-scale performance (loose bounds)
    assert 0.55 < a_m8 < 0.95, f"{name} matched 8x8 AUROC {a_m8:.3f} outside sanity bounds - model loading suspect"

# ---------- upload ----------
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp55_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp55 {bio} results" + (" (smoke)" if SMOKE else ""))
meth_out = d.iloc[te_idx][["chrom", "start", "end", "label_binary"]].copy()
meth_out["M"] = np.where(valid, M, np.nan).astype(np.float32)
meth_out["cov_sum"] = cov_sum.astype(np.float32)
meth_out["n_calls"] = n_calls.astype(np.int32)
meth_out["valid"] = valid
meth_out.to_parquet("meth.parquet", index=False)
api.upload_file(path_or_fileobj="meth.parquet", path_in_repo=f"{PFX}{bio}_exp55_meth.parquet",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp55 {bio} methylation" + (" (smoke)" if SMOKE else ""))
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
