# %% [markdown]
# # 24 - Does the K562 model score track functional readouts beyond composition and DNase? (experiment W3.1)
#
# Two external K562 functional readouts, K562 ONLY (no statement about GM12878, T cells or any other cell type):
#  A. ENCODE K562 STARR-seq (experiment ENCSR312UQM, element table ENCFF253GJJ, GRCh38): rank correlation of the saved K562 models' scores with STARR activity.
#  B. CRISPRi element-gene benchmark (EngreitzLab/CRISPR_comparison, training_K562, GRCh38): among tested elements that overlap a K562 cCRE (ENCFF464BRU),
#     does the model score separate CRISPRi hits (Regulated = significant and negative effect) from tested non-hits better than distance-to-TSS and DNase signal?
# Sources and access checks: docs/data/w31_sources.md (opened 2026-12-03).
#
# Models: the saved K562 models of notebooks 07 (ShallowCNN, AttnCNN) and 11 (wide 6-mer XGBoost), seeds 0-2, seed-averaged probability, no retraining.
# They were trained to separate K562 cCREs from GC-matched background on chromosomes other than 19-22. To avoid scoring sequence the models trained on,
# BOTH analyses use only regions on the held-out chromosomes chr19-22 (the same four test chromosomes as notebooks 07-15). Each 1,000 bp scoring window is centred on the
# region midpoint. Held-out counts (from the sources check): CRISPR 487 elements / 2,517 pairs (62 hits), STARR 10,246 rows.
#
# PRECOMMITTED READING (written before any run):
#  Composition covariates C: GC fraction and CpG observed/expected of the scoring window (a repeat fraction is not available for these windows; stated limitation).
#  DNase covariate D: mean K562 DNase-seq signal (ENCSR000EOT, ENCFF413AHU and ENCFF936BDN averaged) over the window, log1p.
#  Partial Spearman: ranks of all variables, then residuals after regressing on [ranks of covariates and their squares], then Pearson correlation of residuals.
#  A. Activity = first value column of ENCFF253GJJ (labelled log2FoldChange). Per model family (xgb_wide, shallow_cnn, attn_cnn; no pooling of families):
#     G_C  = partial Spearman(score, activity | C);   G_CD = partial Spearman(score, activity | C, D).  Reported also: partial Spearman(D, activity | C).
#     95% CI: block bootstrap over 1 Mb genomic blocks (1000 draws).
#     H1 (functional signal beyond composition): G_CD above 0.05 AND the lower CI bound above 0 (DNase is always in the conditioning set, so G_C alone never decides).
#     H0: otherwise (point estimate at or below 0.05, or the interval includes 0). G_C is reported without a rule.
#     Sensitivity: activity replaced by log2(outputCount/inputCount) from the same file; also the Spearman between the two (printed; if far from 1 the column meaning is unconfirmed).
#  B. Unit: tested element-gene pairs whose element overlaps a K562 cCRE, chromosomes chr19-22.
#     Amendment made after the smoke run and before the full run: ENCFF464BRU is the whole registry with K562-specific class labels, so "K562 cCRE" is defined as class containing
#     PLS, pELS or dELS (PRIMARY); sensitivity: any class except Low-DNase. The decision rule below applies to the primary set only. Predictors: model score (per family), minus distanceToTSS, DHS.RPM (benchmark column).
#     Metric: AUPRC (primary). 95% CI: cluster bootstrap over elements (1000 draws). Reported with the prevalence (AUPRC of a random ranking).
#     H1 (model adds ranking information over the simple baselines): for a family, AUPRC(model) minus max(AUPRC(distance), AUPRC(DHS.RPM)) has a lower CI bound above 0
#        (the max is re-selected inside each bootstrap draw, a conservative choice).
#     H0: otherwise. With about 60 positive pairs, wide intervals are expected; a wide interval including 0 is "not shown", not "no effect".
#  Limitations stated in advance:
#   - Circularity: cCREs are defined from DNase and histone marks, the CRISPR and STARR libraries were selected using the same marks, and the models were trained on cCRE labels,
#     so agreement is partly built in. The DNase-only baseline is the answer to this, and it is always included.
#   - Plasmid STARR-seq favours GC-rich fragments; GC and CpG are conditioned on, but nonlinear composition effects beyond squares are not.
#   - STARR table: windows called significant (both directions), so activity is range-restricted and selected; the column semantics are unconfirmed (see w31_sources.md).
#   - CRISPRi hits depend on power and on dataset (Gasperini2019, Nasser2021, Schraivogel2020 differ in design); no per-dataset adjustment in the primary analysis.
#   - Only four chromosomes; autocorrelated STARR windows handled by block bootstrap only.
#  A pass would show only that model scores carry rank information about these readouts after conditioning; it would not show the model uses mechanism.
# No pretrained language models. CPU only (no accelerator).

# %%
import glob, json, os, subprocess, sys, time, urllib.request, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2]
B_BOOT = 20 if SMOKE else 1000
TEST_CHROMS = ["chr19", "chr20", "chr21", "chr22"]
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/w31")
TMP.mkdir(exist_ok=True)
FAMS = ["xgb_wide", "shallow_cnn", "attn_cnn"]
print("smoke", SMOKE, "xgboost", xgb.__version__, flush=True)

URL_CRISPR = "https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/main/resources/crispr_data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
URL_STARR = "https://www.encodeproject.org/files/ENCFF253GJJ/@@download/ENCFF253GJJ.bed.gz"
URL_CCRE = "https://www.encodeproject.org/files/ENCFF464BRU/@@download/ENCFF464BRU.bed.gz"
URL_DNASE = [f"https://www.encodeproject.org/files/{a}/@@download/{a}.bigWig" for a in ("ENCFF413AHU", "ENCFF936BDN")]


def fetch(url, name):
    p = TMP / name
    if not p.exists():
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, p)
                break
            except Exception as e:  # noqa: BLE001
                print("fetch retry", name, e, flush=True)
                time.sleep(5)
        assert p.exists(), f"could not download {url}"
    return p


# %% [markdown]
# ## Inputs (downloaded inside Kaggle; existence was checked beforehand and is recorded in docs/data/w31_sources.md)

# %%
cr = pd.read_csv(fetch(URL_CRISPR, "crispr_k562.tsv.gz"), sep="\t")
cr["hit"] = cr.Regulated.astype(str).str.upper().eq("TRUE").astype(int)
print("CRISPR pairs", len(cr), "hits", int(cr.hit.sum()), flush=True)
assert len(cr) == 10356 and cr.hit.sum() == 471, (len(cr), cr.hit.sum())  # values seen in the access check
cr = cr[cr.chrom.isin(TEST_CHROMS)].reset_index(drop=True)
print("held-out pairs", len(cr), "hits", int(cr.hit.sum()), "elements", cr[["chrom", "chromStart", "chromEnd"]].drop_duplicates().shape[0], flush=True)

st = pd.read_csv(fetch(URL_STARR, "starr_ENCFF253GJJ.bed.gz"), sep="\t", header=None,
                 names=["chrom", "start", "end", "name", "score", "strand", "act_lfc", "c8_input", "c9_output", "mlogP", "mlogQ"])
print("STARR rows", len(st), flush=True)
assert len(st) == 87667
st = st[st.chrom.isin(TEST_CHROMS)].reset_index(drop=True)
st["act_ratio"] = np.log2((st.c9_output + 1e-3) / (st.c8_input + 1e-3))
chk = spearmanr(st.act_lfc, st.act_ratio)
ACT_CHECK = {"rows_heldout": int(len(st)), "spearman_firstcol_vs_log2_out_over_in": float(chk.correlation), "median_firstcol": float(st.act_lfc.median()),
             "median_input_col": float(st.c8_input.median()), "median_output_col": float(st.c9_output.median())}
print("activity semantics check", ACT_CHECK, flush=True)
if SMOKE:
    st = st.sample(min(len(st), 800), random_state=0).reset_index(drop=True)

cc = pd.read_csv(fetch(URL_CCRE, "k562_ccre_ENCFF464BRU.bed.gz"), sep="\t", header=None)
print("cCRE head\n", cc.head(3).to_string(), "\nncol", cc.shape[1], "rows", len(cc), flush=True)
cc = cc.rename(columns={0: "chrom", 1: "start", 2: "end"})
# The file is the whole registry (about 926k rows) with K562-specific class labels in column 9 (seen in the smoke run: DNase-only, Low-DNase, PLS,CTCF-bound, ...).
# "K562 cCRE" therefore needs a class rule. Primary: class contains PLS, pELS or dELS (promoter/enhancer-like, the classes of the training positives plus pELS).
# Sensitivity: any class except Low-DNase.
print("cCRE K562 class counts", cc[9].astype(str).str.split(",").str[0].value_counts().head(10).to_dict(), flush=True)
CC_SETS = {"ccre": cc[cc[9].astype(str).str.contains("PLS|pELS|dELS", regex=True)], "ccre_any": cc[~cc[9].astype(str).str.startswith("Low-DNase")]}
print({k: len(v) for k, v in CC_SETS.items()}, flush=True)


def overlaps(chrom, s, e, cset):
    """True where [s,e) overlaps any interval of cset on the same chromosome."""
    res = np.zeros(len(s), dtype=bool)
    for ch in np.unique(chrom):
        g = cset[cset.chrom == ch].sort_values("start")
        starts, ends = g.start.values, np.maximum.accumulate(g.end.values)
        m = chrom == ch
        i = np.searchsorted(starts, e[m], side="left")
        res[m] = (i > 0) & (ends[np.maximum(i - 1, 0)] > s[m])
    return res


# %% [markdown]
# ## Windows and sequence (GRCh38 from the Kaggle dataset used by notebook 01)

# %%
el = cr[["chrom", "chromStart", "chromEnd"]].drop_duplicates().rename(columns={"chromStart": "start", "chromEnd": "end"}).reset_index(drop=True)
el["kind"] = "crispr"
el["rid"] = -1
sw0 = st[["chrom", "start", "end"]].copy()
sw0["kind"] = "starr"
sw0["rid"] = st.index.values
W = pd.concat([el, sw0], ignore_index=True)
mid = (W.start.values + W.end.values) // 2
W["ws"] = mid - 500
W["we"] = W.ws + 1000
for _k, _v in CC_SETS.items():
    W[_k] = overlaps(W.chrom.values, W.start.values, W.end.values, _v)

fa = {}
for c in TEST_CHROMS:
    m = glob.glob(f"/kaggle/input/**/Homo_sapiens.GRCh38.dna.chromosome.{c[3:]}.fa", recursive=True)
    assert m, f"genome fasta for {c} missing; attach aliabedimadiseh/grch38-human-genome-dna"
    with open(m[0]) as fh:
        fa[c] = "".join(l.strip() for l in fh if not l.startswith(">")).upper()
    print(c, len(fa[c]), flush=True)
W["seq"] = [fa[c][s:e] for c, s, e in zip(W.chrom, W.ws, W.we)]
assert (W.seq.str.len() == 1000).all()
W["n_frac"] = W.seq.str.count("N") / 1000.0
W = W[W.n_frac < 0.05].reset_index(drop=True)
print("windows", W.kind.value_counts().to_dict(), "crispr windows in cCRE", int(W[W.kind == "crispr"].ccre.sum()), flush=True)
del fa

# %% [markdown]
# ## Features and models (definitions identical to notebook 13)

# %%
LUT = np.full(256, -1, dtype=np.int64)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i
ENC = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    ENC[ord(c)] = i


def kmer_features(seqs, k=6):
    X = np.zeros((len(seqs), 4**k), dtype=np.float32)
    for r, s in enumerate(seqs):
        a = LUT[np.frombuffer(s.encode(), dtype=np.uint8)]
        n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j : j + n]
            ok &= seg >= 0
            idx = idx * 4 + np.where(seg >= 0, seg, 0)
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


def onehot_batch(idx):
    return F.one_hot(idx.clamp(max=4), 5)[..., :4].float().permute(0, 2, 1)


def revcomp(idx):
    return torch.where(idx < 4, 3 - idx, idx).flip(-1)


class ShallowCNN(nn.Module):
    def __init__(self, n_filters=128, k=15):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        return self.fc(self.drop(F.relu(self.conv(x)).amax(-1))).squeeze(-1)


class AttnCNN(nn.Module):
    def __init__(self, n_filters=128, k=15, heads=4):
        super().__init__()
        self.conv1 = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.pool = nn.MaxPool1d(4)
        self.conv2 = nn.Conv1d(n_filters, n_filters, 7, padding=3)
        self.attn = nn.MultiheadAttention(n_filters, heads, batch_first=True)
        self.norm = nn.LayerNorm(n_filters)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters * 2, 1)

    def forward(self, x):
        h = self.pool(F.relu(self.conv1(x)))
        h = F.relu(self.conv2(h)).permute(0, 2, 1)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm(h + a)
        return self.fc(self.drop(torch.cat([h.mean(1), h.amax(1)], -1))).squeeze(-1)


CNNS = {"shallow_cnn": ShallowCNN, "attn_cnn": AttnCNN}


@torch.no_grad()
def cnn_predict(model, seqs):
    X = torch.from_numpy(np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs]))
    model.eval()
    ps = []
    for i in range(0, len(X), 512):
        xb = X[i : i + 512].long()
        ps.append(((torch.sigmoid(model(onehot_batch(xb))) + torch.sigmoid(model(onehot_batch(revcomp(xb))))) / 2).float())
    return torch.cat(ps).numpy()


seqs = W.seq.tolist()
W["gc"] = [(s.count("G") + s.count("C")) / len(s) for s in seqs]
W["cpg_oe"] = cpg_oe(seqs)
S = {}
for s in SEEDS:
    w = glob.glob(f"/kaggle/input/**/k562_xgb_k6_wide_s{s}.ubj", recursive=True)
    assert w, f"missing k562 xgb s{s}"
    clf = xgb.XGBClassifier()
    clf.load_model(w[0])
    S[f"xgb_wide_s{s}"] = np.concatenate([clf.predict_proba(kmer_features(seqs[i : i + 2000], 6))[:, 1] for i in range(0, len(seqs), 2000)])
    for name, cls in CNNS.items():
        w = glob.glob(f"/kaggle/input/**/k562_{name}_s{s}.pt", recursive=True)
        assert w, f"missing k562 {name} s{s}"
        model = cls()
        model.load_state_dict(torch.load(w[0], map_location="cpu"))
        S[f"{name}_s{s}"] = cnn_predict(model, seqs)
    print(f"[{time.time()-T0:.0f}s] seed {s} scored", flush=True)
for f in FAMS:
    W[f"score_{f}"] = np.mean([S[f"{f}_s{s}"] for s in SEEDS], axis=0)
print(W[[f"score_{f}" for f in FAMS]].describe().round(3).to_string(), flush=True)

# %% [markdown]
# ## K562 DNase signal over each window

# %%
try:
    import pyBigWig
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyBigWig"], check=True)
    import pyBigWig
bws = [pyBigWig.open(str(fetch(u, u.rsplit("/", 1)[1]))) for u in URL_DNASE]
dn = np.full(len(W), np.nan)
for j, (c, s, e) in enumerate(zip(W.chrom, W.ws, W.we)):
    v = [b.stats(c, int(s), int(e), type="mean", exact=True)[0] for b in bws]
    v = [x for x in v if x is not None]
    if v:
        dn[j] = np.mean(v)
W["dnase"] = np.log1p(np.clip(dn, 0, None))
print("dnase missing", int(W.dnase.isna().sum()), "median", float(W.dnase.median()), flush=True)
W["dnase"] = W.dnase.fillna(W.dnase.median())
for b in bws:
    b.close()
W.drop(columns=["seq"]).to_parquet(OUT / "window_scores.parquet", index=False)

# %% [markdown]
# ## Analysis A: partial Spearman with STARR activity

# %%
def rk(a):
    return (rankdata(a, axis=0) - 0.5) / len(a)


def design(Z):
    R = rk(Z)
    return np.column_stack([np.ones(len(R)), R, R**2])


def resid(v, D):
    return v - D @ np.linalg.lstsq(D, v, rcond=None)[0]


def pspear(x, y, Z):
    D = design(Z)
    a, b = resid(rk(x), D), resid(rk(y), D)
    return float(np.corrcoef(a, b)[0, 1])


sw = W[W.kind == "starr"].reset_index(drop=True)
sw["act"] = st.act_lfc.values[sw.rid.values.astype(int)]
sw["act_ratio"] = st.act_ratio.values[sw.rid.values.astype(int)]
sw["block"] = sw.chrom + ":" + (sw.start // 1_000_000).astype(str)
C = sw[["gc", "cpg_oe"]].values
CD = sw[["gc", "cpg_oe", "dnase"]].values
rng = np.random.default_rng(0)
blocks = sw.block.values
ub = np.unique(blocks)
bidx = {b: np.where(blocks == b)[0] for b in ub}


def boot_idx():
    pick = rng.choice(ub, len(ub), replace=True)
    return np.concatenate([bidx[b] for b in pick])


BI = [boot_idx() for _ in range(B_BOOT)]
ROWS = []
for actcol in ("act", "act_ratio"):
    y = sw[actcol].values
    for f in FAMS + ["dnase_only"]:
        x = sw["dnase"].values if f == "dnase_only" else sw[f"score_{f}"].values
        for gname, Z in (("G_C", C), ("G_CD", CD)):
            if f == "dnase_only" and gname == "G_CD":
                continue
            est = pspear(x, y, Z)
            bs = [pspear(x[ii], y[ii], Z[ii]) for ii in BI]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ROWS.append({"activity": actcol, "predictor": f, "gain": gname, "estimate": est, "ci_lo": lo, "ci_hi": hi, "n": len(sw)})
    print(f"[{time.time()-T0:.0f}s] A done for {actcol}", flush=True)
A = pd.DataFrame(ROWS)
A["H1_pass"] = (A.gain == "G_CD") & (A.estimate > 0.05) & (A.ci_lo > 0)
A.to_csv(OUT / "starr_partial_spearman.csv", index=False)
print(A.round(4).to_string(), flush=True)
raw = {f: float(spearmanr(sw[f"score_{f}"], sw.act).correlation) for f in FAMS}
raw["dnase"] = float(spearmanr(sw.dnase, sw.act).correlation)
raw["gc"] = float(spearmanr(sw.gc, sw.act).correlation)
raw["cpg_oe"] = float(spearmanr(sw.cpg_oe, sw.act).correlation)
print("raw Spearman with activity", raw, flush=True)

# %% [markdown]
# ## Analysis B: CRISPRi hits among cCRE-overlapping tested elements

# %%
cb_all = cr.rename(columns={"chromStart": "start", "chromEnd": "end"}).merge(
    W[W.kind == "crispr"][["chrom", "start", "end", "ccre", "ccre_any", "gc", "cpg_oe", "dnase"] + [f"score_{f}" for f in FAMS]].drop_duplicates(["chrom", "start", "end"]),
    on=["chrom", "start", "end"], how="inner")
cb_all["eid"] = cb_all.chrom + ":" + cb_all.start.astype(str) + "-" + cb_all.end.astype(str)
cb_all["neg_dist"] = -cb_all.distanceToTSS.abs()
SUMMARY_B = {}
PRIMARY_B = None
for tag, flag in (("primary_PLS_pELS_dELS", "ccre"), ("sensitivity_nonLowDNase", "ccre_any")):
    cb = cb_all[cb_all[flag]].reset_index(drop=True)
    y = cb.hit.values
    PRED = {**{f: cb[f"score_{f}"].values for f in FAMS}, "neg_distance_to_TSS": cb.neg_dist.values, "DHS_RPM": cb["DHS.RPM"].values,
            "dnase_window_bigwig": cb.dnase.values, "gc": cb.gc.values, "cpg_oe": cb.cpg_oe.values}
    print(f"B [{tag}] pairs", len(cb), "hits", int(y.sum()), "elements", cb.eid.nunique(), "prevalence", round(float(y.mean()), 4), flush=True)
    groups = {e: np.where(cb.eid.values == e)[0] for e in cb.eid.unique()}
    ge = list(groups)
    rngb = np.random.default_rng(1)
    BS = []
    for _ in range(B_BOOT):
        pick = rngb.choice(len(ge), len(ge), replace=True)
        BS.append(np.concatenate([groups[ge[i]] for i in pick]))

    def ap(p, idx, y=y):
        yy = y[idx]
        return average_precision_score(yy, p[idx]) if yy.sum() > 0 else np.nan

    full = np.arange(len(y))
    ROWB = []
    for name, p in PRED.items():
        bs = np.array([ap(p, ii) for ii in BS])
        ROWB.append({"predictor": name, "auprc": ap(p, full), "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5), "prevalence": float(y.mean()), "n_pairs": len(y), "n_pos": int(y.sum())})
    B = pd.DataFrame(ROWB)
    base = np.array([[ap(PRED["neg_distance_to_TSS"], ii), ap(PRED["DHS_RPM"], ii)] for ii in BS])
    base_pt = max(ap(PRED["neg_distance_to_TSS"], full), ap(PRED["DHS_RPM"], full))
    DIFF = []
    for f in FAMS:
        m = np.array([ap(PRED[f], ii) for ii in BS])
        d = m - base.max(axis=1)
        est = ap(PRED[f], full) - base_pt
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        DIFF.append({"family": f, "auprc_minus_best_baseline": est, "ci_lo": lo, "ci_hi": hi, "H1_pass": bool(lo > 0)})
    D = pd.DataFrame(DIFF)
    B.to_csv(OUT / f"crispr_auprc_{tag}.csv", index=False)
    D.to_csv(OUT / f"crispr_auprc_diff_vs_best_baseline_{tag}.csv", index=False)
    print(B.round(4).to_string(), "\n", D.round(4).to_string(), flush=True)
    SUMMARY_B[tag] = {"pairs": int(len(cb)), "hits": int(y.sum()), "elements": int(cb.eid.nunique())}

json.dump({"smoke": SMOKE, "seeds": SEEDS, "bootstrap": B_BOOT, "activity_check": ACT_CHECK, "starr_windows_scored": int(len(sw)), "crispr_B": SUMMARY_B,
           "raw_spearman_starr": raw, "runtime_s": round(time.time() - T0), "accelerator": "none (CPU)"},
          open(OUT / "summary.json", "w"), indent=1)
print(f"done in {time.time()-T0:.0f}s", flush=True)
