# %% [markdown]
# # 28 - Is the CpG gradient across cCRE classes a chromatin-state effect? Methylation, TF occupancy and motif add-ins (experiment W4.3)
#
# Notebook 12: XGBoost 4-mer SHAP shows a CpG gradient (share of |SHAP| on CG-containing 4-mers PLS 0.37-0.42 > pELS 0.30-0.34 > dELS 0.27-0.29).
# Open question: does the gradient reflect biology measured outside the sequence, or the way the labels are defined?
# Data (verified through the ENCODE API, see docs/data/w43_sources.md): K562 and GM12878 whole-genome bisulfite (ENCSR765JPC, ENCSR890UQO;
# gemBS CpG calls, GRCh38, 2 replicates each) and 14-15 TF ChIP-seq optimal-IDR peak sets per biosample. Windows: the 1 kb windows of the
# GC-matched v2.1 tables (notebook 02 output), all classes (PLS, pELS, dELS, background), all splits for descriptive parts, the canonical test
# chromosomes for model parts. No GPU is used (CPU kernel, internet on to fetch ENCODE files; no secrets).
#
# CIRCULARITY (stated before any result): PLS requires a DNase site, TSS proximity and high H3K4me3; H3K4me3 sits at unmethylated CpG-rich sites
# (background knowledge, not verified here). So low methylation and high CpG content at PLS windows can follow from the label definition, and
# DNase openness also drives ChIP peak calling. A result consistent with "the gradient tracks unmethylated CpG-rich chromatin" cannot separate
# label definition from regulatory biology. Only a result AGAINST it would be informative about the circularity. SHAP explains the model, not the cell.
#
# Window methylation M = reads-weighted mean (sum of coverage*pct/100 over sum of coverage) of all CpG calls (both strands, both replicates pooled)
# in [start, end). A window is "covered" if it has >= 10 reads and >= 3 CpG calls; uncovered windows are dropped from methylation analyses and the
# fraction dropped is reported. CpG o/e and GC are computed from the window sequence (as in notebook 12). "Matched" = reweighting background
# windows to the class composition over 10 CpG-o/e deciles x 5 GC quintiles (cells computed on the biosample's pooled windows).
#
# PRECOMMITTED READING (written before any run). Four parts, K562 and GM12878 evaluated separately; gap = class mean minus matched-background mean.
#  H1 (methylation parallels the gradient): in BOTH biosamples, gap_M(PLS) <= -0.15 with the 95% window-bootstrap interval entirely below 0, AND
#     gap_M(PLS) - gap_M(dELS) < 0 with its interval entirely below 0 (PLS more depleted than dELS). H0: neither biosample satisfies both. Mixed otherwise.
#     A pass is the expected consequence of the label definition (circularity above) and is NOT independent evidence of mechanism.
#  H2 (methylation adds to composition): per biosample and class vs background on the GC+CpG-matched, covered test windows, AUROC of XGBoost on
#     [GC, CpG o/e, M] minus AUROC on [GC, CpG o/e], 3 seeds averaged, 95% test-window bootstrap. Pass for a class if gain >= 0.05 with the interval
#     above 0 in both biosamples. Reported for PLS, pELS, dELS; the rule is applied to PLS and dELS separately.
#  H3 (TF occupancy follows the gradient): occupancy = a window overlaps an IDR peak of the TF. Ratio R_c = occupancy(class c) / occupancy of
#     matched background (same reweighting). Per biosample, a TF "follows the gradient" if R_PLS >= R_pELS >= R_dELS. Gradient claimed if >= 2/3 of the
#     TFs with data follow it in BOTH biosamples. Reported also: ratios with 95% bootstrap intervals; the number of TFs with R_dELS > 1 (CI above 1).
#  H4 (motif add-ins for dELS): features = max log-odds score over both strands of the JASPAR matrix of each listed TF having an exact-name matrix
#     (highest information content if several). Gain = AUROC([GC, CpG o/e] + real motif scores) - AUROC([GC, CpG o/e]) for dELS vs background on the
#     GC+CpG-matched test windows (all windows, covered or not), 3 seeds. CONTROL: the same number of matrices with positions permuted (same column
#     composition, same information content, motif order destroyed), 2 permutation sets. Pass if real gain >= 0.02 with interval above 0 in BOTH
#     biosamples AND real gain minus mean control gain > 0 with interval above 0 in both. Also reported (no rule): PLS and pELS.
#  Limitations stated in advance: ChIP experiments come from different labs and antibodies (occupancy rates are not comparable across TFs); IDR peaks are
#  biased toward open chromatin (so toward the labels); a window is 1 kb and a peak of ~200-600 bp counts as overlap; WGBS coverage is uneven in
#  GC-rich windows; my selection of 16 TFs is not exhaustive; bootstrap intervals resample test or pooled windows and do not carry model-training or
#  matched-cell variance; XGBoost has fixed untuned parameters (400 trees max, depth 4, early stopping on the validation chromosomes). No T-cell analysis
#  (no verified T-cell WGBS). No pretrained language models.

# %%
import glob, gzip, hashlib, json, os, platform, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as TF_
import xgboost as xgb
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
B_BOOT = 20 if SMOKE else 500
SEEDS = [0] if SMOKE else [0, 1, 2]
BIOS = ["k562", "gm12878"]
CELL = {"k562": "K562", "gm12878": "GM12878"}
CLASSES = ["PLS", "pELS", "dELS"]
CMAP = {"non-regulatory": "background", "PLS": "PLS", "pELS": "pELS", "dELS": "dELS"}
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/w43")
TMP.mkdir(parents=True, exist_ok=True)
ENCODE = "https://www.encodeproject.org/files/{a}/@@download/{a}.{e}.gz"
# Verified through the ENCODE API (docs/data/w43_sources.md). md5 = ENCODE's value for the .gz file.
WGBS = {
    "k562": [("ENCFF660IHA", "b942bcb20f7c8f969f57d5f6c4ea8ac3"), ("ENCFF328NMN", "4675320ae32ea166ad4de06b37220542")],
    "gm12878": [("ENCFF570TIL", "024581714bc2289e08faedd2e335f3e8"), ("ENCFF614QHA", "c21abade0e713685807dadd863f9e49f")],
}
if SMOKE:  # one replicate each: exercises download, parsing and every analysis path
    WGBS = {b: v[:1] for b, v in WGBS.items()}
CHIP = json.loads(r"""[{"cell": "GM12878", "tf": "CTCF", "exp": "ENCSR000AKB", "file": "ENCFF356LIU", "md5": "bec0a5b3954eadf15bf0e901b863b037"}, {"cell": "GM12878", "tf": "E2F4", "exp": "ENCSR000DYY", "file": "ENCFF687SFB", "md5": "563c0d5cee7b626c61508bddca8d0fa4"}, {"cell": "GM12878", "tf": "ELF1", "exp": "ENCSR841NDX", "file": "ENCFF948CPI", "md5": "4c3b138d189d14558311eafc7bdc5880"}, {"cell": "GM12878", "tf": "EP300", "exp": "ENCSR000BHB", "file": "ENCFF510FUM", "md5": "e5671af475cef3c62bdaba84b37c57e1"}, {"cell": "GM12878", "tf": "GABPA", "exp": "ENCSR331HPA", "file": "ENCFF946ACA", "md5": "3eb48d3f5e84af61257eedd43cb78961"}, {"cell": "GM12878", "tf": "MAX", "exp": "ENCSR000DZF", "file": "ENCFF270NAL", "md5": "7c7213a90e1e95819536c530e0fa54b8"}, {"cell": "GM12878", "tf": "NFYA", "exp": "ENCSR000DNN", "file": "ENCFF278GJK", "md5": "6ff434803bec3ea663a04dcdb5e91a2c"}, {"cell": "GM12878", "tf": "NRF1", "exp": "ENCSR000DZO", "file": "ENCFF652BRY", "md5": "074167810e21167ebe5514044b7a9555"}, {"cell": "GM12878", "tf": "POLR2A", "exp": "ENCSR000BGD", "file": "ENCFF455ZLJ", "md5": "09d7e00ece3d0d68c1485b38d2c7fe64"}, {"cell": "GM12878", "tf": "REST", "exp": "ENCSR000BGF", "file": "ENCFF274BBE", "md5": "fa6628790c3f493dcfca9008a5581857"}, {"cell": "GM12878", "tf": "TAF1", "exp": "ENCSR000BGS", "file": "ENCFF540AAP", "md5": "b57a74e5aefde946a17deafa312166e5"}, {"cell": "GM12878", "tf": "USF1", "exp": "ENCSR000BGI", "file": "ENCFF701QXK", "md5": "240ff17a5ab330385ccb93838dbe7fc6"}, {"cell": "GM12878", "tf": "YY1", "exp": "ENCSR000BNP", "file": "ENCFF223MUF", "md5": "e0c1a03030d40720438ac80e3b88653f"}, {"cell": "GM12878", "tf": "ZBTB33", "exp": "ENCSR000BHC", "file": "ENCFF773OQL", "md5": "4d7c3c256c2860a663dfe7f237fd63f8"}, {"cell": "K562", "tf": "CTCF", "exp": "ENCSR000AKO", "file": "ENCFF519CXF", "md5": "7828af6ccfcb579226ce54757b98f05b"}, {"cell": "K562", "tf": "E2F4", "exp": "ENCSR000EWL", "file": "ENCFF225TLP", "md5": "bdda78cf9f5c0857af42c0c6077cd1c1"}, {"cell": "K562", "tf": "ELF1", "exp": "ENCSR000BMD", "file": "ENCFF463GCH", "md5": "425ae520c266a3da61db4b1767c41189"}, {"cell": "K562", "tf": "EP300", "exp": "ENCSR000EGE", "file": "ENCFF755HCK", "md5": "0f3d11026ed80414d813c56b0c574482"}, {"cell": "K562", "tf": "GABPA", "exp": "ENCSR000BLO", "file": "ENCFF124HAC", "md5": "02eada5e9e0de75b0ff67b7d443fead1"}, {"cell": "K562", "tf": "MAX", "exp": "ENCSR000BLP", "file": "ENCFF900NVQ", "md5": "601ed3798660585b840d49abb2d4cb1c"}, {"cell": "K562", "tf": "MYC", "exp": "ENCSR000EGJ", "file": "ENCFF492XUU", "md5": "de1e6fbb2410c41327714236770bd01e"}, {"cell": "K562", "tf": "NFYA", "exp": "ENCSR000EGR", "file": "ENCFF302CPE", "md5": "7edd9048d520370449e8277c99d9e666"}, {"cell": "K562", "tf": "NRF1", "exp": "ENCSR494TDU", "file": "ENCFF543STN", "md5": "a0c264cf57e6f232c64edeacf60a911a"}, {"cell": "K562", "tf": "POLR2A", "exp": "ENCSR000BMR", "file": "ENCFF182YZG", "md5": "b944c338bd7ff9253c3498707b9b6b12"}, {"cell": "K562", "tf": "REST", "exp": "ENCSR000BMW", "file": "ENCFF023ZUW", "md5": "32adbc5e9e50c18860ffbb3c15be97b6"}, {"cell": "K562", "tf": "SP1", "exp": "ENCSR991ELG", "file": "ENCFF452LDK", "md5": "c9f1fe671a19405e9d00c16311861993"}, {"cell": "K562", "tf": "TAF1", "exp": "ENCSR000BKS", "file": "ENCFF453TIB", "md5": "fb8f377ae4ee66faf20bbc08f92960dc"}, {"cell": "K562", "tf": "USF1", "exp": "ENCSR000BKT", "file": "ENCFF717KGR", "md5": "265cbc2d514f989af73979fec5570bb3"}, {"cell": "K562", "tf": "YY1", "exp": "ENCSR000BKU", "file": "ENCFF953BTB", "md5": "5e0d8c3af8f5ee9de64681feb5dc4bfe"}, {"cell": "K562", "tf": "ZBTB33", "exp": "ENCSR876GXA", "file": "ENCFF556STK", "md5": "fbe90617a2d058c5b6c374a662588443"}]""")
MIN_READS, MIN_CALLS = 10, 3
N_H4_TRAIN_CAP = 6000 if SMOKE else 30000
print("smoke", SMOKE, "torch", torch.__version__, "xgboost", xgb.__version__, "cpus", os.cpu_count(), flush=True)


def fetch(acc, ext, md5, tries=3):
    dest = TMP / f"{acc}.{ext}.gz"
    if dest.exists() and hashlib.md5(dest.read_bytes() if dest.stat().st_size < 5e8 else b"").hexdigest() == md5:
        return dest
    for t in range(tries):
        try:
            t1 = time.time()
            h = hashlib.md5()
            with requests.get(ENCODE.format(a=acc, e=ext), stream=True, timeout=120, allow_redirects=True) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for ch in r.iter_content(1 << 22):
                        f.write(ch)
                        h.update(ch)
            ok = h.hexdigest() == md5
            print(f"[{time.time()-T0:.0f}s] {acc}: {dest.stat().st_size/1e6:.0f} MB in {time.time()-t1:.0f}s md5 {'OK' if ok else 'MISMATCH ' + h.hexdigest()}", flush=True)
            if ok:
                return dest
        except Exception as e:  # noqa: BLE001
            print("fetch error", acc, str(e)[:150], flush=True)
            time.sleep(5)
    raise RuntimeError(f"could not fetch {acc} with matching md5 (is encodeproject.org reachable from this kernel?)")


# %% [markdown]
# ## Windows (notebook 02 output) and sequence composition

# %%
m = glob.glob("/kaggle/input/**/k562_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
W = {}
for b in BIOS:
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet", columns=["id", "chrom", "start", "end", "classification", "gc", "split", "sequence"])
    d["cls"] = d.classification.map(CMAP)
    assert d.cls.notna().all(), d.classification.unique()
    if SMOKE:
        d = d.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 4000), random_state=0)).reset_index(drop=True)
    cg = d.sequence.str.count("CG").values.astype(float)
    c_, g_ = d.sequence.str.count("C").values.astype(float), d.sequence.str.count("G").values.astype(float)
    L = d.sequence.str.len().values.astype(float)
    d["oe"] = (cg / L) / (np.maximum(c_, 1) / L * np.maximum(g_, 1) / L)
    d["gc"] = d.gc.astype(float)
    q_oe = np.quantile(d.oe, np.linspace(0, 1, 11)[1:-1])
    q_gc = np.quantile(d.gc, np.linspace(0, 1, 6)[1:-1])
    d["cell"] = np.digitize(d.oe, q_oe) * 5 + np.digitize(d.gc, q_gc)
    W[b] = d.reset_index(drop=True)
    print(b, len(d), d.cls.value_counts().to_dict(), d.split.value_counts().to_dict(), flush=True)

# %% [markdown]
# ## WGBS: download, parse, window methylation

# %%
QC = []


def load_wgbs(paths, chroms):
    store = {}
    qc = {"lines": 0, "pct_min": 1e9, "pct_max": -1e9, "cov_sum": 0.0, "cov_max": 0}
    for p in paths:
        with gzip.open(p, "rt") as fh:
            for ch in pd.read_csv(fh, sep="\t", header=None, usecols=[0, 1, 9, 10], dtype={0: str, 1: np.int64, 9: np.int32, 10: np.float32},
                                  quoting=3, chunksize=4_000_000):
            # columns: 0 chrom, 1 start, 9 coverage, 10 percent methylated (see docs/data/w43_sources.md)
                qc["lines"] += len(ch)
                qc["pct_min"] = min(qc["pct_min"], float(ch[10].min()))
                qc["pct_max"] = max(qc["pct_max"], float(ch[10].max()))
                qc["cov_sum"] += float(ch[9].sum())
                qc["cov_max"] = max(qc["cov_max"], int(ch[9].max()))
                ch = ch[ch[0].isin(chroms)]
                for c, g in ch.groupby(0):
                    store.setdefault(c, []).append((g[1].values, (g[9].values * g[10].values / 100.0).astype(np.float64), g[9].values.astype(np.float64)))
        print(f"[{time.time()-T0:.0f}s] parsed {p.name}: {qc['lines']:,} lines so far", flush=True)
    assert 0 <= qc["pct_min"] and qc["pct_max"] <= 100, qc  # column 11 is a percentage
    return store, qc


def window_meth(d, store):
    n = len(d)
    M, NC, RD = np.full(n, np.nan), np.zeros(n, int), np.zeros(n)
    ch = d.chrom.values
    for c in np.unique(ch):
        if c not in store:
            continue
        pos = np.concatenate([a[0] for a in store[c]])
        meth = np.concatenate([a[1] for a in store[c]])
        cov = np.concatenate([a[2] for a in store[c]])
        o = np.argsort(pos, kind="stable")
        pos, meth, cov = pos[o], meth[o], cov[o]
        cm, cc = np.r_[0.0, np.cumsum(meth)], np.r_[0.0, np.cumsum(cov)]
        ix = np.where(ch == c)[0]
        lo = np.searchsorted(pos, d.start.values[ix], "left")
        hi = np.searchsorted(pos, d.end.values[ix], "left")
        reads, ml = cc[hi] - cc[lo], cm[hi] - cm[lo]
        NC[ix], RD[ix] = hi - lo, reads
        ok = (reads >= MIN_READS) & ((hi - lo) >= MIN_CALLS)
        M[ix[ok]] = ml[ok] / reads[ok]
    return M, NC, RD


for b in BIOS:
    paths = [fetch(a, "bed", md5) for a, md5 in WGBS[b]]
    store, qc = load_wgbs(paths, set(W[b].chrom.unique()))
    M, NC, RD = window_meth(W[b], store)
    W[b]["M"], W[b]["ncalls"], W[b]["reads"] = M, NC, RD
    qc.update({"biosample": b, "files": [a for a, _ in WGBS[b]], "windows": len(M), "windows_covered": int(np.isfinite(M).sum()),
               "frac_covered": float(np.isfinite(M).mean()), "median_calls_per_window": float(np.median(NC)), "median_reads_per_window": float(np.median(RD)),
               "mean_cov_per_call": qc["cov_sum"] / max(qc["lines"], 1)})
    QC.append(qc)
    print(b, {k: qc[k] for k in ("lines", "frac_covered", "median_calls_per_window", "mean_cov_per_call", "pct_min", "pct_max")}, flush=True)
    del store
    for p in paths:
        p.unlink()  # free disk
pd.DataFrame(QC).drop(columns=["files"]).to_csv(OUT / "wgbs_qc.csv", index=False)

# %% [markdown]
# ## TF peaks: overlap with windows

# %%


def merge_intervals(s, e):
    o = np.argsort(s, kind="stable")
    s, e = s[o], e[o]
    cm = np.maximum.accumulate(e)
    new = np.r_[True, s[1:] > cm[:-1]]
    st = np.flatnonzero(new)
    return s[new], np.maximum.reduceat(e, st)


def overlap(d, peaks):
    hit = np.zeros(len(d), bool)
    for c, g in peaks.groupby(0):
        ms, me = merge_intervals(g[1].values, g[2].values)
        ix = np.where(d.chrom.values == c)[0]
        if len(ix) == 0:
            continue
        i = np.searchsorted(ms, d.end.values[ix], "left") - 1
        hit[ix] = (i >= 0) & (me[np.clip(i, 0, None)] > d.start.values[ix])
    return hit


OCC = {b: {} for b in BIOS}
PEAKQC = []
for r in CHIP:
    b = {"K562": "k562", "GM12878": "gm12878"}[r["cell"]]
    p = fetch(r["file"], "bed", r["md5"])
    pk = pd.read_csv(p, sep="\t", header=None, usecols=[0, 1, 2], dtype={0: str})
    OCC[b][r["tf"]] = overlap(W[b], pk)
    PEAKQC.append({"biosample": b, "tf": r["tf"], "experiment": r["exp"], "file": r["file"], "peaks": len(pk), "window_frac_overlapping": float(OCC[b][r["tf"]].mean())})
    p.unlink()
pd.DataFrame(PEAKQC).to_csv(OUT / "tf_peak_qc.csv", index=False)
print(pd.DataFrame(PEAKQC).groupby("biosample").window_frac_overlapping.describe(), flush=True)

# %% [markdown]
# ## Matched comparisons (H1 methylation, H3 TF occupancy)

# %%


def std_stat(x, cell, mc, mb, ok):
    """Class mean and background mean reweighted to the class composition over cells that contain both."""
    c, bk = mc & ok, mb & ok
    nc, nb = np.bincount(cell[c], minlength=50), np.bincount(cell[bk], minlength=50)
    sc, sb = np.bincount(cell[c], weights=x[c], minlength=50), np.bincount(cell[bk], weights=x[bk], minlength=50)
    use = (nc > 0) & (nb > 0)
    w = nc[use].sum()
    if w == 0:
        return np.nan, np.nan
    return sc[use].sum() / w, (nc[use] * sb[use] / nb[use]).sum() / w


def ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)


ROWS_CLASS, ROWS_DEC, ROWS_GAP, ROWS_TF = [], [], [], []
GAPB = {}  # (b, class) -> bootstrap gaps of M
for b in BIOS:
    d = W[b]
    cell, cls = d.cell.values, d.cls.values
    x_M = d.M.values
    okM = np.isfinite(x_M)
    xM0 = np.where(okM, x_M, 0.0)
    masks = {c: cls == c for c in CLASSES + ["background"]}
    for c, mk in masks.items():
        dd = d[mk]
        ROWS_CLASS.append({"biosample": b, "class": c, "n": int(mk.sum()), "frac_covered": float(okM[mk].mean()), "mean_M": float(np.nanmean(x_M[mk])),
                           "median_M": float(np.nanmedian(x_M[mk])), "frac_M_below_0.2": float((x_M[mk & okM] < 0.2).mean()), "mean_cpg_oe": float(dd.oe.mean()),
                           "mean_gc": float(dd.gc.mean()), "median_calls": float(dd.ncalls.median())})
        for dec in range(10):
            sel = mk & (cell // 5 == dec) & okM
            ROWS_DEC.append({"biosample": b, "class": c, "oe_decile": dec, "n": int(sel.sum()), "mean_M": float(x_M[sel].mean()) if sel.sum() else np.nan})
    tfs = sorted(OCC[b])
    rng = np.random.default_rng(11)
    N = len(d)
    boot = {("M", c): [] for c in CLASSES}
    for t in tfs:
        for c in CLASSES:
            boot[(t, c)] = []
    obs = {}
    for k in ["M"] + tfs:
        x = xM0 if k == "M" else OCC[b][k].astype(float)
        ok = okM if k == "M" else np.ones(N, bool)
        for c in CLASSES:
            mc_, mb_ = std_stat(x, cell, masks[c], masks["background"], ok)
            obs[(k, c)] = (mc_, mb_)
    for _ in range(B_BOOT):
        j = rng.integers(0, N, N)
        cj, clj = cell[j], cls[j]
        mk_ = {c: clj == c for c in CLASSES + ["background"]}
        for k in ["M"] + tfs:
            x = (xM0 if k == "M" else OCC[b][k].astype(float))[j]
            ok = okM[j] if k == "M" else np.ones(N, bool)
            for c in CLASSES:
                a, bb = std_stat(x, cj, mk_[c], mk_["background"], ok)
                boot[(k, c)].append(a - bb if k == "M" else (a / bb if bb and bb > 0 else np.nan))
    for c in CLASSES:
        a, bb = obs[("M", c)]
        lo, hi = ci(boot[("M", c)])
        ROWS_GAP.append({"biosample": b, "class": c, "stat": "gap_M_vs_matched_bg", "class_mean": a, "matched_bg_mean": bb, "value": a - bb, "ci_lo": lo, "ci_hi": hi})
        GAPB[(b, c)] = np.array(boot[("M", c)])
    for a_, b_ in [("PLS", "dELS"), ("PLS", "pELS"), ("pELS", "dELS")]:
        diff = GAPB[(b, a_)] - GAPB[(b, b_)]
        pt = (obs[("M", a_)][0] - obs[("M", a_)][1]) - (obs[("M", b_)][0] - obs[("M", b_)][1])
        lo, hi = ci(diff)
        ROWS_GAP.append({"biosample": b, "class": f"{a_}-{b_}", "stat": "gap_difference", "class_mean": np.nan, "matched_bg_mean": np.nan, "value": pt, "ci_lo": lo, "ci_hi": hi})
    for t in tfs:
        for c in CLASSES:
            a, bb = obs[(t, c)]
            lo, hi = ci(boot[(t, c)])
            ROWS_TF.append({"biosample": b, "tf": t, "class": c, "occ_class": a, "occ_matched_bg": bb, "ratio": a / bb if bb and bb > 0 else np.nan, "ci_lo": lo, "ci_hi": hi,
                            "occ_raw": float(OCC[b][t][masks[c]].mean()), "occ_raw_bg": float(OCC[b][t][masks["background"]].mean())})
    print(f"[{time.time()-T0:.0f}s] {b} H1/H3 bootstrap done", flush=True)
for n_, rows in [("class_summary", ROWS_CLASS), ("meth_by_cpg_decile", ROWS_DEC), ("methylation_gaps", ROWS_GAP), ("tf_occupancy_ratios", ROWS_TF)]:
    pd.DataFrame(rows).to_csv(OUT / f"{n_}.csv", index=False)
G, TFR = pd.DataFrame(ROWS_GAP), pd.DataFrame(ROWS_TF)
print(pd.DataFrame(ROWS_CLASS).round(3).to_string(), flush=True)
print(G.round(3).to_string(), flush=True)

# %% [markdown]
# ## Models (H2 methylation, H4 motifs): matched test sets

# %%


def matched_mask(gc, oe, y, nb=8, seed=0):
    rng = np.random.default_rng(seed)
    bg = [np.digitize(c_, np.quantile(c_, np.linspace(0, 1, nb + 1)[1:-1])) for c_ in (gc, oe)]
    cell = bg[0] * nb + bg[1]
    keep = np.zeros(len(y), bool)
    for u in np.unique(cell):
        pi, ni = np.where((cell == u) & (y == 1))[0], np.where((cell == u) & (y == 0))[0]
        n = min(len(pi), len(ni))
        if n:
            keep[rng.choice(pi, n, replace=False)] = True
            keep[rng.choice(ni, n, replace=False)] = True
    return keep


def fit_pred(Xtr, ytr, Xva, yva, Xte, seeds):
    P = []
    for s in seeds:
        mdl = xgb.XGBClassifier(n_estimators=30 if SMOKE else 400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                eval_metric="auc", early_stopping_rounds=10 if SMOKE else 30, n_jobs=os.cpu_count(), random_state=s)
        mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        P.append(mdl.predict_proba(Xte)[:, 1])
    return np.mean(P, axis=0)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(y) > 20 and y.min() != y.max() else np.nan


def boot_gain(y, pa, pb, B, seed=5):
    rng = np.random.default_rng(seed)
    n = len(y)
    g = []
    for _ in range(B):
        j = rng.integers(0, n, n)
        g.append(auc(y[j], pa[j]) - auc(y[j], pb[j]))
    return g


def read_meme(path):
    motifs, cur = [], None
    for line in open(path):
        if line.startswith("MOTIF"):
            parts = line.split()
            cur = {"id": parts[1], "name": " ".join(parts[2:]), "rows": []}
            motifs.append(cur)
        elif cur is not None and line.strip() and line[0] in " 0123456789." and not line.startswith("letter"):
            vals = line.split()
            if len(vals) == 4:
                cur["rows"].append([float(v) for v in vals])
    for mt in motifs:
        P = np.array(mt.pop("rows"))
        P = (P + 1e-3) / (P + 1e-3).sum(1, keepdims=True)
        mt["P"] = P
        mt["ic"] = float((2 + (P * np.log2(P)).sum(1)).sum())
    return motifs


jm = glob.glob("/kaggle/input/**/jaspar2024_core_vert_nr.meme", recursive=True)
assert jm, "attach dataset irg-jaspar2024"
JASPAR = read_meme(jm[0])
TFNAMES = sorted({r["tf"] for r in CHIP})
MOT, MOTLOG = [], []
for t in TFNAMES:
    cand = [mt for mt in JASPAR if mt["name"].upper() == t.upper()]
    if cand:
        best = max(cand, key=lambda z: z["ic"])
        MOT.append((t, best))
    MOTLOG.append({"tf": t, "n_exact_name_matrices": len(cand), "used": max(cand, key=lambda z: z["ic"])["id"] if cand else ""})
pd.DataFrame(MOTLOG).to_csv(OUT / "motifs_used.csv", index=False)
print(pd.DataFrame(MOTLOG).to_string(), flush=True)
assert len(MOT) >= 5, "too few TF names have an exact-name JASPAR matrix"


def make_filters(pwms):
    Wd = max(len(P) for P in pwms)
    f = np.zeros((2 * len(pwms), 4, Wd), np.float32)
    for i, P in enumerate(pwms):
        S = np.log2(P / 0.25)
        f[2 * i, :, : len(P)] = S.T
        f[2 * i + 1, :, : len(P)] = S[::-1, ::-1].T  # reverse complement
    return torch.from_numpy(f)


LUT = np.full(256, 4, np.uint8)
for i, c_ in enumerate("ACGT"):
    LUT[ord(c_)] = i


def scan(seqs, filt, bs=1000):
    out = np.empty((len(seqs), filt.shape[0] // 2), np.float32)
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            a = np.stack([LUT[np.frombuffer(s.encode(), np.uint8)] for s in seqs[i : i + bs]])
            oh = TF_.one_hot(torch.from_numpy(a).long(), 5)[..., :4].permute(0, 2, 1).float()
            y = TF_.conv1d(oh, filt).amax(2).numpy()
            out[i : i + bs] = np.maximum(y[:, 0::2], y[:, 1::2])
    return out


rngp = np.random.default_rng(101)
REAL = [mt["P"] for _, mt in MOT]
CTRL = [[P[rngp.permutation(len(P))] for P in REAL] for _ in range(2)]
FILT = make_filters(REAL + CTRL[0] + CTRL[1])
NM = len(REAL)
ROWS_H2, ROWS_H4 = [], []
for b in BIOS:
    d = W[b]
    tr_, va_, te_ = [(d.split == s).values for s in ("train", "val", "test")]
    # ---- H4 motif scores: scan the rows needed (all val/test, capped train)
    rs = np.random.default_rng(3)
    trix = np.where(tr_)[0]
    keep_tr = rs.choice(trix, min(len(trix), N_H4_TRAIN_CAP), replace=False)
    need = np.sort(np.concatenate([keep_tr, np.where(va_ | te_)[0]]))
    t1 = time.time()
    SC = np.full((len(d), 3 * NM), np.nan, np.float32)
    SC[need] = scan(d.sequence.values[need].tolist(), FILT)
    print(f"[{time.time()-T0:.0f}s] {b}: scanned {len(need)} windows with {3*NM} matrices in {time.time()-t1:.0f}s", flush=True)
    base = d[["gc", "oe"]].values.astype(np.float32)
    for c in CLASSES:
        y_all = (d.cls == c).values.astype(int)
        inpair = ((d.cls == c) | (d.cls == "background")).values
        # H2 on covered windows
        cv = np.isfinite(d.M.values)
        for tag, rowmask, feats in [("H2", cv, {"base": base, "plus_M": np.c_[base, d.M.fillna(0).values.astype(np.float32)]})]:
            tr, va, te = [inpair & rowmask & s for s in (tr_, va_, te_)]
            tix = np.where(te)[0]
            keep = matched_mask(d.gc.values[tix], d.oe.values[tix], y_all[tix])
            tix = tix[keep]
            if len(tix) < 100 or y_all[tr].sum() < 50 or y_all[va].sum() < 10:
                print("skip", tag, b, c, len(tix), flush=True)
                continue
            pr = {k: fit_pred(X[tr], y_all[tr], X[va], y_all[va], X[tix], SEEDS) for k, X in feats.items()}
            yt = y_all[tix]
            g = boot_gain(yt, pr["plus_M"], pr["base"], B_BOOT)
            lo, hi = ci(g)
            ROWS_H2.append({"biosample": b, "class": c, "n_test_matched": int(len(tix)), "auroc_base": auc(yt, pr["base"]), "auroc_plus_M": auc(yt, pr["plus_M"]),
                            "gain": auc(yt, pr["plus_M"]) - auc(yt, pr["base"]), "ci_lo": lo, "ci_hi": hi})
        # H4 on all windows with scores
        has = np.isfinite(SC[:, 0])
        tr, va, te = [inpair & has & s for s in (tr_, va_, te_)]
        tix = np.where(te)[0]
        keep = matched_mask(d.gc.values[tix], d.oe.values[tix], y_all[tix])
        tix = tix[keep]
        if len(tix) < 100 or y_all[tr].sum() < 50 or y_all[va].sum() < 10:
            print("skip H4", b, c, len(tix), flush=True)
            continue
        sets = {"base": base, "real": np.c_[base, SC[:, :NM]], "ctrl1": np.c_[base, SC[:, NM : 2 * NM]], "ctrl2": np.c_[base, SC[:, 2 * NM :]]}
        pr = {k: fit_pred(X[tr], y_all[tr], X[va], y_all[va], X[tix], SEEDS) for k, X in sets.items()}
        yt = y_all[tix]
        a0 = auc(yt, pr["base"])
        gr = boot_gain(yt, pr["real"], pr["base"], B_BOOT)
        gc1 = boot_gain(yt, pr["ctrl1"], pr["base"], B_BOOT)
        gc2 = boot_gain(yt, pr["ctrl2"], pr["base"], B_BOOT)
        gd = np.array(gr) - (np.array(gc1) + np.array(gc2)) / 2
        row = {"biosample": b, "class": c, "n_test_matched": int(len(tix)), "n_train": int(tr.sum()), "auroc_base": a0}
        for k, gb in [("real", gr), ("ctrl1", gc1), ("ctrl2", gc2)]:
            lo, hi = ci(gb)
            row.update({f"gain_{k}": auc(yt, pr[k]) - a0, f"gain_{k}_lo": lo, f"gain_{k}_hi": hi})
        lo, hi = ci(gd)
        row.update({"gain_real_minus_ctrl": row["gain_real"] - (row["gain_ctrl1"] + row["gain_ctrl2"]) / 2, "gain_real_minus_ctrl_lo": lo, "gain_real_minus_ctrl_hi": hi})
        ROWS_H4.append(row)
    print(f"[{time.time()-T0:.0f}s] {b} models done", flush=True)
H2, H4 = pd.DataFrame(ROWS_H2), pd.DataFrame(ROWS_H4)
H2.to_csv(OUT / "h2_methylation_gain.csv", index=False)
H4.to_csv(OUT / "h4_motif_gain.csv", index=False)
print(H2.round(4).to_string(), flush=True)
print(H4.round(4).to_string(), flush=True)

# %% [markdown]
# ## Decisions (rules from the header; applied mechanically)

# %%
DEC = {}
# H1
h1 = {}
for b in BIOS:
    gp = G[(G.biosample == b) & (G["class"] == "PLS")].iloc[0]
    df = G[(G.biosample == b) & (G["class"] == "PLS-dELS")].iloc[0]
    h1[b] = {"gap_PLS": gp.value, "gap_PLS_ci": [gp.ci_lo, gp.ci_hi], "PLS_minus_dELS": df.value, "diff_ci": [df.ci_lo, df.ci_hi],
             "pass": bool(gp.value <= -0.15 and gp.ci_hi < 0 and df.value < 0 and df.ci_hi < 0)}
n1 = sum(v["pass"] for v in h1.values())
DEC["H1"] = {"per_biosample": h1, "verdict": "H1" if n1 == 2 else ("H0" if n1 == 0 else "mixed")}
# H2
h2 = {}
for c in ("PLS", "dELS"):
    r = {b: (lambda x: None if x.empty else {"gain": float(x.iloc[0].gain), "ci": [float(x.iloc[0].ci_lo), float(x.iloc[0].ci_hi)],
                                              "pass": bool(x.iloc[0].gain >= 0.05 and x.iloc[0].ci_lo > 0)})(H2[(H2.biosample == b) & (H2["class"] == c)]) for b in BIOS}
    h2[c] = {"per_biosample": r, "pass": bool(all(v is not None and v["pass"] for v in r.values()))}
DEC["H2"] = h2
# H3
h3 = {}
for b in BIOS:
    t = TFR[TFR.biosample == b].pivot(index="tf", columns="class", values="ratio")
    t["follows"] = (t.PLS >= t.pELS) & (t.pELS >= t.dELS)
    tci = TFR[(TFR.biosample == b) & (TFR["class"] == "dELS")].set_index("tf")
    h3[b] = {"n_tf": int(len(t)), "n_follow": int(t.follows.sum()), "frac_follow": float(t.follows.mean()), "n_dELS_ratio_gt1_ci": int((tci.ci_lo > 1).sum()),
             "follows": {k: bool(v) for k, v in t.follows.items()}}
DEC["H3"] = {"per_biosample": h3, "gradient_claimed": bool(all(v["frac_follow"] >= 2 / 3 for v in h3.values()))}
# H4
h4 = {}
for b in BIOS:
    x = H4[(H4.biosample == b) & (H4["class"] == "dELS")]
    if x.empty:
        h4[b] = None
        continue
    x = x.iloc[0]
    h4[b] = {"gain_real": float(x.gain_real), "ci": [float(x.gain_real_lo), float(x.gain_real_hi)], "real_minus_ctrl": float(x.gain_real_minus_ctrl),
             "diff_ci": [float(x.gain_real_minus_ctrl_lo), float(x.gain_real_minus_ctrl_hi)],
             "pass": bool(x.gain_real >= 0.02 and x.gain_real_lo > 0 and x.gain_real_minus_ctrl > 0 and x.gain_real_minus_ctrl_lo > 0)}
DEC["H4"] = {"per_biosample": h4, "pass": bool(all(v is not None and v["pass"] for v in h4.values()))}
json.dump(DEC, open(OUT / "decisions.json", "w"), indent=1, default=float)
print(json.dumps(DEC, indent=1, default=float), flush=True)
for b in BIOS:
    W[b].drop(columns=["sequence"]).assign(**{f"occ_{t}": OCC[b][t] for t in OCC[b]}).to_parquet(OUT / f"windows_annotated_{b}.parquet", index=False)
json.dump({"smoke": SMOKE, "seeds": SEEDS, "bootstrap": B_BOOT, "min_reads": MIN_READS, "min_calls": MIN_CALLS, "h4_train_cap": N_H4_TRAIN_CAP, "wgbs_files": WGBS,
           "n_chip_files": len(CHIP), "n_motifs": NM, "torch": torch.__version__, "xgboost": xgb.__version__, "python": platform.python_version(), "cpus": os.cpu_count(),
           "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
