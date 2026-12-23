"""Experiment 56 (functional validation overlay: STARR/CRISPRi).

Precommitted design and rules: docs/research/exp54_63_plans.md #56. K562 only. Reported with
ranks and bootstrap intervals; no H rule (external labels too noisy).

Window lists are rebuilt exactly as run 24 (20261203_irg-24-k562-functional, docs/data/w31_sources.md):
- STARR: ENCODE ENCSR312UQM element quantifications ENCFF253GJJ (bed.gz), chr19-22 (10,246 rows
  expected), 1,000 bp windows centred on the region midpoint, activity = the first value column
  (log2-fold-change-like; run 24 caveat: its semantics are unconfirmed - it correlates 0.913 with
  log2(output/input), re-checked in-job). Windows with > 5% N bases are dropped (run 24's filter).
- CRISPRi: EngreitzLab/CRISPR_comparison EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz,
  chr19-22 elements (487 expected) overlapping a K562 cCRE of class PLS/pELS/dELS (primary rule of
  run 24; cCRE file ENCFF464BRU, class = first token of column 10), 1,000 bp windows centred on the
  element midpoint, label = the benchmark's Regulated flag per element-gene pair.

Models (all trained on the K562 cCRE benchmark, no retraining):
- tuned 6-mer XGBoost  (PxALabs/irg-tuning-budget models/k562_xgb_k6_best.ubj, exp 23/33)
- ShallowCNN           (PxALabs/irg-cnn-baselines weights/k562/shallow_cnn/seed{0,1,2}, seed-averaged,
                        the notebook-07 architecture run 24 used)
- CIM                  (PxALabs/irg-cim-models k562_full_seed{0,1,2} + meta, exp-39 fleet, seed-averaged)
- AlphaGenome          (exp-40 protocol: mean predicted DNase over the central 1 kb of the 1 MB
                        interval, ontology term EFO:0002067; scored fresh because exp 40 covers only
                        the benchmark test windows)

Metrics: STARR: AUROC against binarized activity (activity > 0, precommitted here because AUROC
needs a binary label) and Spearman against the continuous column (run-24 style), 1 Mb block
bootstrap (1,000 draws). CRISPRi: AUPRC over element-gene pairs with an element cluster bootstrap
(1,000 draws). The precommitted statement is the ORDERING of the families and its interval across
bootstrap resamples (per-pair P(i > j) and per-family median rank).

Usage: python score.py [LIMIT]
  LIMIT: optional cap on STARR windows / CRISPR pairs (smoke only; also shrinks bootstrap to 200)
Outputs: exp56_result.json and exp56_windows.parquet -> PxALabs/irg-cim-runs.
"""
import json, os, subprocess, sys, time, urllib.request

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas",
                    "numpy<2", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors",
                    "alphagenome", "pyfaidx"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-2000:], flush=True)
assert r.returncode == 0
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from scipy.stats import rankdata, spearmanr
import xgboost as xgb
from sklearn.metrics import average_precision_score
from safetensors.torch import load_file

tokn = os.environ["HF_TOKEN"]
api = HfApi(token=tokn)
RUNS_REPO = "PxALabs/irg-cim-runs"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
SMOKE = LIMIT is not None
assert LIMIT is None or LIMIT > 0
PFX = "smoke_" if SMOKE else ""
BOOT = 200 if SMOKE else 1000
TEST_CHROMS = ["chr19", "chr20", "chr21", "chr22"]
FASTA_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
AG_TERM = "EFO:0002067"  # K562
FAMILIES = ["xgb6", "shallow_cnn", "cim", "alphagenome"]


def jdump(o, p):
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1)


def dl(url, path):
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mid_window(chrom, start, end):
    mid = (int(start) + int(end)) // 2
    return chrom, mid - 500, mid + 500


# ---------- STARR windows (run 24 protocol) ----------
t0 = time.time()
sp = dl("https://www.encodeproject.org/files/ENCFF253GJJ/@@download/ENCFF253GJJ.bed.gz", "/tmp/starr.bed.gz")
starr = pd.read_csv(sp, sep="\t", header=None,
                    names=["chrom", "start", "end", "name", "score", "strand", "act", "in", "out", "p", "q"])
starr = starr[starr.chrom.isin(TEST_CHROMS)].reset_index(drop=True)
print(f"STARR rows on chr19-22: {len(starr)} (run 24: 10,246)", flush=True)
sanity = spearmanr(starr.act.values, np.log2((starr["out"] + 1e-9) / (starr["in"] + 1e-9))).statistic
print(f"sanity: spearman(first col, log2(out/in)) = {sanity:.3f} (run 24: 0.913)", flush=True)
assert sanity > 0.8, "STARR first value column no longer tracks log2(out/in) - semantics changed"
starr[["wchrom", "wstart", "wend"]] = starr.apply(
    lambda r: pd.Series(mid_window(r.chrom, r.start, r.end)), axis=1)

# ---------- CRISPR windows (run 24 protocol) ----------
cp = dl("https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/main/resources/crispr_data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz",
        "/tmp/crispr.tsv.gz")
crispr = pd.read_csv(cp, sep="\t", low_memory=False)
crispr = crispr[crispr.chrom.isin(TEST_CHROMS)].reset_index(drop=True)
n_elem = crispr[["chrom", "chromStart", "chromEnd"]].drop_duplicates().shape[0]
print(f"CRISPR pairs on chr19-22: {len(crispr)}, distinct elements: {n_elem} (run 24: 487 elements)", flush=True)
kp = dl("https://www.encodeproject.org/files/ENCFF464BRU/@@download/ENCFF464BRU.bed.gz", "/tmp/k562ccre.bed.gz")
ccre = pd.read_csv(kp, sep="\t", header=None, usecols=[0, 1, 2, 9], names=["chrom", "start", "end", "cls"])
ccre["primary"] = ccre.cls.str.split(",").str[0]
keep_ccre = ccre[ccre.primary.isin(["PLS", "pELS", "dELS"])]
print(f"K562 cCREs (PLS/pELS/dELS): {len(keep_ccre)} of {len(ccre)} registry rows", flush=True)


def overlaps_any(df):
    """Interval overlap of each df row (chrom/chromStart/chromEnd) with any kept cCRE."""
    out = np.zeros(len(df), dtype=bool)
    sub = keep_ccre[keep_ccre.chrom.isin(TEST_CHROMS)]
    for ch in TEST_CHROMS:
        ws = sub[sub.chrom == ch].sort_values("start")
        starts, ends = ws.start.values, ws.end.values
        sel = np.where(df.chrom.values == ch)[0]
        for i in sel:
            s0, e0 = df.chromStart.values[i], df.chromEnd.values[i]
            j = np.searchsorted(starts, e0, "left")  # cCREs with start < e0
            if j > 0 and ends[:j].max() > s0:
                out[i] = True
    return out


crispr["over_ccre"] = overlaps_any(crispr)
crispr = crispr[crispr.over_ccre].reset_index(drop=True)
n_pairs, n_hits, n_el = len(crispr), int(crispr.Regulated.sum()), crispr[["chrom", "chromStart", "chromEnd"]].drop_duplicates().shape[0]
print(f"CRISPR pairs overlapping a PLS/pELS/dELS K562 cCRE: {n_pairs} pairs, {n_hits} hits, {n_el} elements "
      f"(run 24: 1,292 / 52 / 258)", flush=True)
crispr[["wchrom", "wstart", "wend"]] = crispr.apply(
    lambda r: pd.Series(mid_window(r.chrom, r.chromStart, r.chromEnd)), axis=1)

# smoke caps
if SMOKE:
    starr = starr.head(LIMIT).reset_index(drop=True)
    crispr = crispr.head(max(LIMIT // 2, 20)).reset_index(drop=True)

# ---------- sequences from hg38 ----------
fp = dl(FASTA_URL, "/tmp/hg38.fa.gz")
if not os.path.exists("/tmp/hg38.fa"):
    print("gunzipping hg38.fa...", flush=True)
    subprocess.run(["bash", "-c", "gunzip -k /tmp/hg38.fa.gz"], check=True)
import pyfaidx

fa = pyfaidx.Fasta("/tmp/hg38.fa")
print(f"hg38 FASTA ready ({time.time()-t0:.0f}s)", flush=True)


def get_seq(chrom, start, end):
    try:
        return str(fa[chrom][start:end]).upper()
    except Exception:
        return ""


for df_, tag in ((starr, "starr"), (crispr, "crispr")):
    seqs = [get_seq(c, s, e) for c, s, e in zip(df_.wchrom, df_.wstart, df_.wend)]
    df_["sequence"] = seqs
    nfrac = np.array([s.count("N") / max(len(s), 1) for s in seqs])
    df_["n_frac"] = nfrac
    drop = (nfrac > 0.05) | (np.array([len(s) == 0 for s in seqs]))
    print(f"{tag}: dropped {drop.sum()} windows with >5% N or missing sequence (run 24 dropped 3 STARR rows)", flush=True)
    df_.drop(df_.index[drop], inplace=True)
    df_.reset_index(drop=True, inplace=True)

# ---------- score with the three local models ----------
class ShallowCNN(nn.Module):  # PxALabs/irg-cnn-baselines model_def.py
    def __init__(self, n_filters=128, k=15):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        return self.fc(self.drop(F.relu(self.conv(x)).amax(-1))).squeeze(-1)


def rc_onehot(x):
    return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class CIM(nn.Module):  # src/models/motif_syntax.py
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
        return self.bias + z @ self.w + ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)


LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i
OH = torch.eye(5)


def encode(seqs):
    return np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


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


@torch.no_grad()
def strand_avg_predict(model, X, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).long()
        oh = onehot(xb.numpy()).cuda()
        out.append((0.5 * (torch.sigmoid(model(oh)) + torch.sigmoid(model(rc_onehot(oh))))).cpu())
    return torch.cat(out).numpy()


def score_sequences(seqs):
    """Returns dict family -> probability scores for the given sequences."""
    X = encode(seqs)
    sc = {}
    xbp = hf_hub_download("PxALabs/irg-tuning-budget", "models/k562_xgb_k6_best.ubj", repo_type="model")
    booster = xgb.Booster()
    booster.load_model(xbp)
    sc["xgb6"] = booster.predict(xgb.DMatrix(kmer_features(X)))
    ps = []
    for seed in (0, 1, 2):
        w = hf_hub_download("PxALabs/irg-cnn-baselines", f"weights/k562/shallow_cnn/seed{seed}.safetensors", repo_type="model")
        m = ShallowCNN().cuda()
        m.load_state_dict(load_file(w))
        ps.append(strand_avg_predict(m, X))
        del m
        torch.cuda.empty_cache()
    sc["shallow_cnn"] = np.mean(ps, axis=0)
    ps = []
    for seed in (0, 1, 2):
        w = hf_hub_download("PxALabs/irg-cim-models", f"k562_full_seed{seed}.safetensors", repo_type="model")
        mj = hf_hub_download("PxALabs/irg-cim-models", f"k562_full_seed{seed}_meta.json", repo_type="model")
        meta = json.load(open(mj))
        m = CIM(meta["n_motifs"], meta["width"], meta["rank"]).cuda()
        sd = load_file(w)
        sd.pop("seed_anchor", None)  # training-only anchor buffer; not needed for inference
        m.load_state_dict(sd)
        ps.append(strand_avg_predict(m, X))
        del m
        torch.cuda.empty_cache()
    sc["cim"] = np.mean(ps, axis=0)
    return sc


t0 = time.time()
sc_starr = score_sequences(starr.sequence.tolist())
print(f"local models scored STARR ({time.time()-t0:.0f}s)", flush=True)
t0 = time.time()
sc_crispr = score_sequences(crispr.sequence.tolist())
print(f"local models scored CRISPR ({time.time()-t0:.0f}s)", flush=True)

# ---------- AlphaGenome (exp-40 protocol) ----------
from alphagenome.models import dna_client
from alphagenome.data import genome

dna_model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])


def ag_score(chrom, start, end):
    iv = genome.Interval(chromosome=chrom, start=int(start), end=int(end)).resize(dna_client.SEQUENCE_LENGTH_1MB)
    for attempt in range(8):
        try:
            out = dna_model.predict_interval(interval=iv, requested_outputs=[dna_client.OutputType.DNASE],
                                             ontology_terms=[AG_TERM])
            dn = out.dnase
            vals = dn.values
            if vals.shape[1] == 0:
                raise ValueError("no DNASE track returned for term " + AG_TERM)
            names = dn.metadata["name"].astype(str).tolist() if "name" in dn.metadata else [AG_TERM] * vals.shape[1]
            ti = names.index(AG_TERM) if AG_TERM in names else 0
            c = (dn.interval.start + dn.interval.end) // 2
            lo, hi = c - 500, c + 500
            lo_off, hi_off = max(lo - dn.interval.start, 0), min(hi - dn.interval.start, vals.shape[0])
            return float(np.mean(vals[lo_off:hi_off, ti]))
        except Exception as e:
            if attempt == 7:
                raise
            wait = min(2 ** attempt * 5, 300)
            print(f"  retry {attempt} after {wait}s: {repr(e)[:120]}", flush=True)
            time.sleep(wait)


t0, done = time.time(), 0
for df_, tag in ((starr, "starr"), (crispr, "crispr")):
    scores = []
    for i, (c, s, e) in enumerate(zip(df_.wchrom, df_.wstart, df_.wend)):
        scores.append(ag_score(c, s, e))
        done += 1
        if done % 200 == 0:
            el = time.time() - t0
            print(f"alphagenome {done} scored, rate {done/el*3600:.0f}/h", flush=True)
    df_["alphagenome"] = scores
sc_starr["alphagenome"] = starr.alphagenome.values
sc_crispr["alphagenome"] = crispr.alphagenome.values
print(f"alphagenome scored all windows in {time.time()-t0:.0f}s", flush=True)

# ---------- metrics + bootstraps ----------
def starr_metrics(ybin, act, sc):
    out = {"auroc": {}, "spearman": {}}
    for f in FAMILIES:
        out["auroc"][f] = fast_auc(ybin, sc[f])
        out["spearman"][f] = float(spearmanr(act, sc[f]).statistic)
    return out


def crispr_metrics(y, sc):
    return {f: float(average_precision_score(y, sc[f])) for f in FAMILIES}


ybin_s = (starr.act.values > 0).astype(np.int64)
act_s = starr.act.values.astype(np.float64)
res = {"smoke": SMOKE, "limit": LIMIT,
       "n": {"starr_windows": len(starr), "starr_pos_activity": int(ybin_s.sum()),
             "crispr_pairs": len(crispr), "crispr_hits": int(crispr.Regulated.sum()),
             "crispr_elements": int(crispr[["wchrom", "wstart", "wend"]].drop_duplicates().shape[0])},
       "sanity_spearman_firstcol_vs_log2oi": float(sanity),
       "starr": starr_metrics(ybin_s, act_s, sc_starr),
       "crispr": crispr_metrics(crispr.Regulated.values.astype(np.int64), sc_crispr),
       "crispr_prevalence": float(crispr.Regulated.mean())}

# STARR: 1 Mb block bootstrap
blocks = (starr.wchrom + ":" + (starr.wstart // 1_000_000).astype(str)).values
ub = np.unique(blocks)
rng = np.random.default_rng(0)
draws = {m: {f: [] for f in FAMILIES} for m in ("auroc", "spearman")}
block_rows = {b: np.where(blocks == b)[0] for b in ub}
for _ in range(BOOT):
    bs = rng.choice(ub, len(ub), replace=True)
    rows = np.concatenate([block_rows[b] for b in bs])
    yy, aa = ybin_s[rows], act_s[rows]
    if yy.min() == yy.max():
        continue
    for f in FAMILIES:
        draws["auroc"][f].append(fast_auc(yy, sc_starr[f][rows]))
        draws["spearman"][f].append(float(spearmanr(aa, sc_starr[f][rows]).statistic))
for m in ("auroc", "spearman"):
    res["starr_boot"] = res.get("starr_boot", {})
    res["starr_boot"][m] = {f: {"lo": float(np.percentile(draws[m][f], 2.5)),
                                 "hi": float(np.percentile(draws[m][f], 97.5))} for f in FAMILIES}

# CRISPR: element cluster bootstrap
elems = (crispr.wchrom + ":" + crispr.wstart.astype(str) + "-" + crispr.wend.astype(str)).values
ue = np.unique(elems)
elem_rows = {e: np.where(elems == e)[0] for e in ue}
y_all = crispr.Regulated.values.astype(np.int64)
cdraws = {f: [] for f in FAMILIES}
for _ in range(BOOT):
    es = rng.choice(ue, len(ue), replace=True)
    rows = np.concatenate([elem_rows[e] for e in es])
    yy = y_all[rows]
    if yy.min() == yy.max():
        continue
    for f in FAMILIES:
        cdraws[f].append(float(average_precision_score(yy, sc_crispr[f][rows])))
res["crispr_boot"] = {f: {"lo": float(np.percentile(cdraws[f], 2.5)), "hi": float(np.percentile(cdraws[f], 97.5))}
                      for f in FAMILIES}

# ordering statement: per-pair P(i>j) and median rank across bootstrap draws
def ordering(metric_draws, label):
    """metric_draws: family -> list of bootstrap metric values (aligned draws)."""
    keys = [f for f in FAMILIES if len(metric_draws[f])]
    n = min(len(metric_draws[f]) for f in keys)
    M = np.array([[metric_draws[f][i] for f in keys] for i in range(n)])  # (draws, families)
    rr = np.argsort(-M, axis=1)  # descending: rank 1 = largest metric
    out = {"pairwise_p": {}, "median_rank": {}, "p_rank1": {}}
    for i, fi in enumerate(keys):
        for j, fj in enumerate(keys):
            if i < j:
                out["pairwise_p"][f"{fi}>{fj}"] = float((M[:, i] > M[:, j]).mean())
        myrank = np.array([int(np.where(rr[d] == i)[0][0]) + 1 for d in range(n)])
        out["median_rank"][fi] = float(np.median(myrank))
        out["p_rank1"][fi] = float((myrank == 1).mean())
    return out


res["ordering"] = {
    "starr_auroc": ordering({f: draws["auroc"][f] for f in FAMILIES}, "starr_auroc"),
    "starr_spearman": ordering({f: draws["spearman"][f] for f in FAMILIES}, "starr_spearman"),
    "crispr_auprc": ordering(cdraws, "crispr_auprc"),
}

# ---------- upload ----------
starr_out = starr[["wchrom", "wstart", "wend", "act", "n_frac"]].copy()
for f in FAMILIES:
    starr_out[f] = sc_starr[f]
crispr_cols = [c for c in ["wchrom", "wstart", "wend", "chrom", "chromStart", "chromEnd",
                            "name", "measuredGeneSymbol", "Regulated"] if c in crispr.columns]
crispr_out = crispr[crispr_cols].copy()
for f in FAMILIES:
    crispr_out[f] = sc_crispr[f]
out = pd.concat([starr_out.assign(dataset="starr"), crispr_out.assign(dataset="crispr")], ignore_index=True)
out.to_parquet("windows.parquet", index=False)
api.upload_file(path_or_fileobj="windows.parquet", path_in_repo=f"{PFX}exp56_windows.parquet",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message="exp56 window scores" + (" (smoke)" if SMOKE else ""))
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp56_result.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message="exp56 results" + (" (smoke)" if SMOKE else ""))
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
