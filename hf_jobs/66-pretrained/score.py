"""Experiment 66 (Sei / ChromBPNet): pretrained predictors under composition-matched control.

Precommitted design and rules: docs/research/exp64_67_plans.md #66. This script scores and reports
per biosample; the aggregate verdicts (R1 in >= 2 of 3 biosamples; R2 in all) are applied offline.

Usage: python score.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional test-row cap (smoke only; never full)

Pinned external resources (verified on the web 2026-12-24 before this run):
  Sei: the plan's https://github.com/FunctionLab/Sei is gone (404); the current home is
    https://github.com/FunctionLab/sei-framework (branch main). Code licence (LICENSE.txt):
    "academic and research use only" (Princeton/Simons/UTSW) - fine for this non-commercial
    research; weights: Zenodo record 4906997, CC-BY-4.0, file sei_model.tar.gz
    (3,281,639,255 bytes, md5 4297aafb711aec4ecccb645b8928ea26), member model/sei.pth
    (architecture model/sei.py, class Sei, input (B,4,4096) one-hot ACGT, output 21,907 chromatin
    profile probabilities; selene non_strand_specific=mean -> average of both strand passes).
    NOTE / deviation from the plan: Sei's chromatin model predicts 21,907 chromatin profiles
    (the repo's own README), not the plan's remembered "1,000-track regulatory profile"; the
    biosample-relevant subset is pinned below (DNase tracks of the biosample's cell types).
    Primary window score = mean over that track group (precommitted here); max also reported.
  ChromBPNet: code https://github.com/kundajelab/chrombpnet (MIT); model zoo = the ENCODE
    ChromBPNet atlas on HF (kundajelab/encode-chrombpnet-*, MIT, hg38). All three biosamples
    have published DNase models, so no cell is dropped:
      tcell   kundajelab/encode-chrombpnet-DNASE-naive-thymus-derived-CD8-positive-al-ENCSR889ONK-ENCSR668QCT
      k562    kundajelab/encode-chrombpnet-DNASE-K562-ENCSR000EOT-ENCSR296UHQ
      gm12878 kundajelab/encode-chrombpnet-DNASE-GM12878-ENCSR000EMT-ENCSR003WJE
    File fold_0/model.chrombpnet_nobias.fold_0.<encid>.h5 (the README's "use for all biological
    discovery" bias-corrected accessibility model), input one-hot (N,2114,4) ACGT, outputlen
    1000 (= our window). Window score = the counts head (predicted log accessibility of the
    central 1 kb), which is monotone in total predicted accessibility over the window.
  hg38 flanks: https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz (UCSC; sha256
    recorded in the result). Contexts: 4096 bp (Sei) and 2114 bp (ChromBPNet) centred on the
    1,000 bp window; edges clamped and N-padded (N -> seeded random base, the selene/bpnet
    convention). A best-effort private cache (PxALabs/irg-ext-cache) is filled by the first job
    so later jobs can pull hg38.fa.gz and sei.pth from the Hub instead of the slow upstreams.

Protocol (exp-40 alphagenome_baseline_plan.md): for each predictor score, on the same test
windows: full AUROC, matched (GC+CpG 8x8) AUROC, invariance gap (R2: <= 0.03), composition
decodability of the score (5-fold CV AUROC of logistic regression on [GC, CpG o/e, repeat
fraction, Alu, L1, simple] predicting score > median), and a paired window bootstrap
(B=2000, seed 0) of (predictor - tuned XGBoost) matched AUROC (R1: lower bound > 0).
The tuned 6-mer XGBoost (32-trial validation search, exp-39 protocol) is re-trained in-job.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/rep (PxALabs/irg-repeat-coverage).
Outputs: per-window scores CSV -> PxALabs/irg-pretrained-scores (private); result JSON ->
PxALabs/irg-cim-runs as pretrained66_{bio}[_smoke].json.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors", "pyfaidx"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
for attempt, spec in enumerate(["tensorflow[and-cuda]==2.15.1", "tensorflow==2.15.1"]):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec], capture_output=True, text=True)
    print("pip tf rc", r.returncode, r.stderr[-800:], flush=True)
    if r.returncode == 0:
        break
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from scipy.stats import rankdata
import xgboost as xgb
import pyfaidx

tokn = os.environ["HF_TOKEN"]
RUNS_REPO, SCORES_REPO, CACHE_REPO = "PxALabs/irg-cim-runs", "PxALabs/irg-pretrained-scores", "PxALabs/irg-ext-cache"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
api = HfApi(token=tokn)

SEI_TAR_URL = "https://zenodo.org/records/4906997/files/sei_model.tar.gz"
SEI_TAR_MD5 = "4297aafb711aec4ecccb645b8928ea26"
SEI_RAW = "https://raw.githubusercontent.com/FunctionLab/sei-framework/main/model/"
FASTA_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
CBP = {"tcell": ("kundajelab/encode-chrombpnet-DNASE-naive-thymus-derived-CD8-positive-al-ENCSR889ONK-ENCSR668QCT",
                 "fold_0/model.chrombpnet_nobias.fold_0.ENCSR889ONK.h5"),
       "k562": ("kundajelab/encode-chrombpnet-DNASE-K562-ENCSR000EOT-ENCSR296UHQ",
                "fold_0/model.chrombpnet_nobias.fold_0.ENCSR000EOT.h5"),
       "gm12878": ("kundajelab/encode-chrombpnet-DNASE-GM12878-ENCSR000EMT-ENCSR003WJE",
                   "fold_0/model.chrombpnet_nobias.fold_0.ENCSR000EMT.h5")}
# Sei biosample DNase track groups: indices into the 21,907-wide chromatin output
# (model/target.names of FunctionLab/sei-framework@main; names audited: all "| DNase |").
SEI_TRACKS = {
    "tcell": [598, 622, 638, 666, 2917, 2947, 2967, 2969, 3052, 3062, 3073, 3128, 3151, 3154, 3156,
              3160, 3220, 3226, 4630, 4631, 4683, 4684, 4685, 4686, 4687, 4688, 4689, 4690, 4691,
              4692, 9748, 9749, 9750, 9751, 9752, 9753, 9754, 9755, 9756, 9757, 9758, 19972, 20432,
              21888, 21889],
    "k562": [1490, 2919, 3167, 4632, 4633, 10715, 10716, 10717, 10718, 10719, 10720, 10721, 10722,
             10723, 10724, 10725, 10726, 10727, 10728, 10729, 10730, 10731, 10732, 10749, 10817,
             10822, 10857, 10954, 10991, 11064, 11100, 11164, 11383, 11427, 11492, 11519, 11530,
             11554, 11625, 11626, 11627, 11660, 11708, 11750, 11773, 11921, 12068, 12073, 12087,
             12177, 12224, 12268, 12318, 12371, 12395, 15938, 21325, 21326],
    "gm12878": [3004, 4531, 4532, 13474, 13480, 13490, 20488, 20502],
}
SEI_IN, CBP_IN = 4096, 2114


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def md5sum(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def sha256sum(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def fetch(url, path, desc=""):
    for att in range(3):  # stdlib only: the job image has no curl/wget
        try:
            urllib.request.urlretrieve(url, path)
            if os.path.exists(path) and os.path.getsize(path) > 0:
                print(f"downloaded {path} ({os.path.getsize(path)/1e6:.0f} MB) {desc}", flush=True)
                return path
        except Exception as e:
            print(f"download attempt {att} failed ({repr(e)[:150]}); retrying", flush=True)
        time.sleep(10)
    raise SystemExit(f"could not download {url}")


def cache_get(filename, url, md5=None):
    """Pull a big artefact from the private cache if present, else upstream (+ best-effort upload)."""
    local = f"/work/{filename}"
    if os.path.exists(local):
        return local
    try:
        p = hf_hub_download(CACHE_REPO, filename, token=tokn, repo_type="dataset", local_dir="/work")
        print(f"cache hit: {filename}", flush=True)
        return p
    except Exception as e:
        print(f"cache miss for {filename} ({repr(e)[:100]})", flush=True)
    fetch(url, local)
    if md5:
        got = md5sum(local)
        if got != md5:
            raise SystemExit(f"MD5 MISMATCH for {filename}: expected {md5}, got {got} - aborting")
        print(f"{filename}: md5 ok", flush=True)
    try:
        api.upload_file(path_or_fileobj=local, path_in_repo=filename, repo_id=CACHE_REPO,
                        repo_type="dataset", commit_message=f"exp66 cache {filename}")
        print(f"uploaded {filename} to {CACHE_REPO}", flush=True)
    except Exception as e:
        print(f"WARNING: cache upload failed ({repr(e)[:150]}); continuing", flush=True)
    return local


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


os.makedirs("/work", exist_ok=True)

# ---------- data ----------
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
te = d[d.split == "test"].reset_index(drop=True)
if SMOKE:
    pos = te[te.label_binary == 1].head(LIMIT // 2)
    neg = te[te.label_binary == 0].head(LIMIT // 2)
    te = pd.concat([pos, neg]).reset_index(drop=True)
print(bio, "scoring", len(te), "test windows", flush=True)


def cpg_oe(ss):
    out = np.zeros(len(ss), dtype=np.float32)
    for i, s in enumerate(ss):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


gc_te = te.gc.values.astype(np.float32); oe_te = cpg_oe(te.sequence.tolist())
yte = te.label_binary.values.astype(np.int64)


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


MK = matched_mask(gc_te, oe_te, yte)
print("matched test rows:", int(MK.sum()), flush=True)

# ---------- hg38 flanks ----------
t0 = time.time()
fa_gz = cache_get("hg38.fa.gz", FASTA_URL)
fa_sha = sha256sum(fa_gz)
fa_path = "/work/hg38.fa"
if not os.path.exists(fa_path):
    print("decompressing hg38.fa ...", flush=True)
    subprocess.run(["gunzip", "-k", fa_gz], check=True)
fa = pyfaidx.Fasta(fa_path)
print(f"hg38 ready ({time.time()-t0:.0f}s, sha256 {fa_sha[:16]})", flush=True)

LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
rng = np.random.default_rng(66)


def context_onehot(seqlen):
    """(N, seqlen) uint8 indices of the window centred in its seqlen context; N->seeded random base."""
    flank = (seqlen - 1000) // 2
    out = np.full((len(te), seqlen), 4, dtype=np.uint8)
    n_pad = 0
    for i, row in te.iterrows():
        chrom = row.chrom
        clen = len(fa[chrom])
        a = max(int(row.start) - flank, 0)
        b = min(int(row.end) + flank, clen)
        sub = np.frombuffer(str(fa[chrom][a:b]).encode(), dtype=np.uint8)
        s = np.full(seqlen, ord("N"), dtype=np.uint8)
        lo = max(flank - (int(row.start) - a), 0)
        s[lo:lo + len(sub)] = sub
        idx = LUT[s]
        out[i] = idx
        if len(sub) < seqlen:
            n_pad += 1
    isn = out == 4
    if isn.any():
        out[isn] = rng.integers(0, 4, isn.sum())  # N -> seeded random base (selene/bpnet convention)
    return out, n_pad


X4096, n_pad_s = context_onehot(SEI_IN)
print(f"Sei contexts built; {n_pad_s} windows clamped at chromosome edges ({time.time()-t0:.0f}s)", flush=True)

# ---------- Sei ----------
t0 = time.time()
sei_py = "/work/sei.py"
fetch(SEI_RAW + "sei.py", sei_py, "(architecture, FunctionLab/sei-framework@main)")
target_names = "/work/target.names"
fetch(SEI_RAW + "target.names", target_names, "(track names)")
names = open(target_names).read().strip().split("\n")
assert len(names) == 21907, f"target.names has {len(names)} rows"
for i in SEI_TRACKS[bio]:
    assert "DNase" in names[i], f"track {i} is not DNase: {names[i]}"
tar = cache_get("sei_model.tar.gz", SEI_TAR_URL, SEI_TAR_MD5)
if not os.path.exists("/work/model/sei.pth"):
    os.makedirs("/work/model", exist_ok=True)
    print("extracting model/sei.pth from tarball ...", flush=True)
    subprocess.run(f"tar xzf {tar} -C /work model/sei.pth", shell=True, check=True)
assert os.path.exists("/work/model/sei.pth"), "sei.pth not extracted"

sys.path.insert(0, "/work")
import importlib.util
spec = importlib.util.spec_from_file_location("sei_arch", sei_py)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sei = mod.Sei().cuda().eval()
sd = torch.load("/work/model/sei.pth", map_location="cpu")
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
sd = {k.replace("module.", ""): v for k, v in sd.items()}
sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}  # selene checkpoint prefix
sei.load_state_dict(sd)
del sd
OH5 = torch.eye(5)
with torch.no_grad():
    pidx = torch.from_numpy(np.random.default_rng(0).integers(0, 4, (2, SEI_IN))).long()
    probe_in = OH5[pidx][:, :, :4].permute(0, 2, 1).float().cuda()
    probe = sei(probe_in)
assert probe.shape == (2, 21907) and torch.isfinite(probe).all(), f"Sei probe failed: {probe.shape}"
print(f"Sei loaded; probe output {tuple(probe.shape)} ({time.time()-t0:.0f}s)", flush=True)

gidx = torch.tensor(SEI_TRACKS[bio], device="cuda")
OH5 = torch.eye(5)


def rcmat(x):  # (B,4,L) one-hot -> reverse complement
    return x[:, [3, 2, 1, 0], :].flip(dims=[2])
sei_scores = np.zeros((len(te), 2), dtype=np.float32)  # mean, max over the track group
with torch.no_grad():
    for i in range(0, len(te), 64):
        xi = torch.from_numpy(X4096[i:i + 64]).long()
        xb = OH5[xi][:, :, :4].permute(0, 2, 1).float().cuda()   # (B,4,4096)
        p = 0.5 * (sei(xb) + sei(rcmat(xb)))
        g = p[:, gidx]
        sei_scores[i:i + 64, 0] = g.mean(dim=1).cpu().numpy()
        sei_scores[i:i + 64, 1] = g.max(dim=1).values.cpu().numpy()
        if (i // 64) % 50 == 0:
            print(f"sei {i}/{len(te)} ({time.time()-t0:.0f}s)", flush=True)
del sei
torch.cuda.empty_cache()
print(f"Sei scored ({time.time()-t0:.0f}s)", flush=True)

# ---------- ChromBPNet ----------
t0 = time.time()
X2114, n_pad_c = context_onehot(CBP_IN)
repo, fname = CBP[bio]
info = api.model_info(repo)
h5 = hf_hub_download(repo, fname, token=None)
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
print("TF GPUs:", tf.config.list_physical_devices("GPU"), f"tf {tf.__version__}", flush=True)
from tensorflow.keras.utils import get_custom_objects
from tensorflow.keras.models import load_model
get_custom_objects().update({"tf": tf})
cbp = load_model(h5, compile=False)
print(f"ChromBPNet loaded from {repo}@{info.sha[:10]} ({time.time()-t0:.0f}s)", flush=True)
OH4 = np.eye(4, dtype=np.float32)
cnt_scores = np.zeros(len(te), dtype=np.float32)
bs = 64
for i in range(0, len(te), bs):
    xb = OH4[X2114[i:i + bs].astype(np.int64)]  # (b, 2114, 4); N already replaced by random bases
    out = cbp.predict(xb, verbose=0)
    prof, cnt = (out[0], out[1]) if isinstance(out, (list, tuple)) else (out, None)
    if cnt is None:  # single-output model: last column is counts in some exports
        cnt = prof[..., -1] if prof.ndim == 3 else prof
    cnt = np.asarray(cnt).reshape(len(xb))
    cnt_scores[i:i + bs] = cnt
    if (i // bs) % 100 == 0:
        print(f"cbpnet {i}/{len(te)} ({time.time()-t0:.0f}s)", flush=True)
del cbp
print(f"ChromBPNet scored ({time.time()-t0:.0f}s)", flush=True)

# ---------- tuned 6-mer XGBoost (exp-39 protocol) ----------
t0 = time.time()
LUT2 = LUT
dall = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
XI_all = np.stack([LUT2[np.frombuffer(s.encode(), dtype=np.uint8)] for s in dall.sequence])
Y_all = dall.label_binary.values.astype(np.int64)
trm, vam = (dall.split.values == "train"), (dall.split.values == "val")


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


KM = kmer_features(XI_all)
dtr = xgb.QuantileDMatrix(KM[trm], Y_all[trm], max_bin=128)
dva = xgb.QuantileDMatrix(KM[vam], Y_all[vam], ref=dtr, max_bin=128)
dte_ = xgb.QuantileDMatrix(KM[dall.split.values == "test"], ref=dtr, max_bin=128)
srng = np.random.default_rng(2301); best = (-1, None, None)


def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))


for i in range(4 if SMOKE else 32):
    c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
         "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
         "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
         "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
    if bst.best_score > best[0]:
        best = (float(bst.best_score), i, bst)
pte_xgb = best[2].predict(dte_, iteration_range=(0, int(best[2].best_iteration) + 1))
xgb_map = dict(zip(dall.id.values[dall.split.values == "test"], pte_xgb))
xgb_te = te.id.map(xgb_map).values.astype(np.float32)
assert np.isfinite(xgb_te).all(), "xgb test predictions not aligned with the scored test table"
del KM, dtr, dva, dte_, XI_all
print(f"xgb6: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True)

# ---------- metrics ----------
PRED = {"sei_mean": sei_scores[:, 0], "sei_max": sei_scores[:, 1], "cbpnet_counts": cnt_scores, "xgb6": xgb_te}
res = {"biosample": bio, "smoke": SMOKE, "n_test": int(len(te)), "n_matched": int(MK.sum()),
       "hg38_fa_gz_sha256": fa_sha, "chrombpnet": {"repo": repo, "file": fname, "sha": info.sha,
                                                   "n_edge_clamped": int(n_pad_c)},
       "sei": {"n_tracks_group": len(SEI_TRACKS[bio]), "n_edge_clamped": int(n_pad_s)},
       "xgb6": {"val_auc": best[0], "trial": best[1]},
       "primary_scores": {"sei_mean": "precommitted primary (group mean)", "cbpnet_counts": "precommitted primary"},
       "metrics": {}}
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

rf = pd.read_parquet("/input/rep/repeat_fractions.parquet")
rf = rf[(rf.biosample == bio) & (rf.negative_strategy == "gc_matched")]
rfd = te[["id"]].merge(rf[["id", "rep_frac", "alu_frac", "l1_frac", "simple_frac"]], on="id", how="left")
assert rfd.rep_frac.notna().all(), "repeat fractions do not cover all windows"
FEAT = np.stack([gc_te, oe_te, rfd.rep_frac.values, rfd.alu_frac.values,
                 rfd.l1_frac.values, rfd.simple_frac.values], axis=1).astype(np.float32)

for m, p in PRED.items():
    full = fast_auc(yte, p); matched = fast_auc(yte[MK], p[MK])
    entry = {"full_auc": full, "matched_auc": matched, "invariance_gap": full - matched,
             "gap_pass_003": bool(full - matched <= 0.03)}
    lab = (p > np.median(p[MK])).astype(int)
    if lab.min() == lab.max():
        entry["composition_decodability_auc"] = None
    else:
        aucs = []
        for trn, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(FEAT, lab):
            lr = LogisticRegression(max_iter=2000).fit(FEAT[trn], lab[trn])
            aucs.append(fast_auc(lab[tst], lr.predict_proba(FEAT[tst])[:, 1]))
        entry["composition_decodability_auc"] = float(np.mean(aucs))
    res["metrics"][m] = entry
    print(m, entry, flush=True)

# paired window bootstrap of (predictor - xgb6) on the matched subset (B=2000, seed 0)
y, a = yte[MK], PRED["xgb6"][MK]
brng = np.random.default_rng(0); n = len(y)
for m in ("sei_mean", "sei_max", "cbpnet_counts"):
    b = PRED[m][MK]
    gaps = []
    for _ in range(2000):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max():
            continue
        gaps.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    gaps = np.array(gaps)
    res["metrics"][m]["vs_xgb6_matched"] = {"point": float(fast_auc(y, b) - fast_auc(y, a)),
                                            "lo95": float(np.percentile(gaps, 2.5)),
                                            "hi95": float(np.percentile(gaps, 97.5)),
                                            "r1_pass_local": bool(np.percentile(gaps, 2.5) > 0)}
    print(m, "vs xgb6:", res["metrics"][m]["vs_xgb6_matched"], flush=True)

# ---------- outputs ----------
csv_path = f"{bio}_scores{'_smoke' if SMOKE else ''}.csv"
out = pd.DataFrame({"id": te.id, "label_binary": yte, "gc": gc_te,
                    "sei_mean": sei_scores[:, 0], "sei_max": sei_scores[:, 1],
                    "cbpnet_counts": cnt_scores, "xgb6_prob": xgb_te})
out.to_csv(csv_path, index=False)
api.upload_file(path_or_fileobj=csv_path, path_in_repo=csv_path, repo_id=SCORES_REPO,
                repo_type="dataset", commit_message=f"exp66 pretrained scores {bio}{' smoke' if SMOKE else ''}")
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}pretrained66_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp66 pretrained predictors {bio}{' smoke' if SMOKE else ''}")
print(json.dumps(res["metrics"], indent=1)[:2000], flush=True)
print("DONE", flush=True)
