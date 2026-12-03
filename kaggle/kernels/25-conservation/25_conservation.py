# %% [markdown]
# # 25 - Does evolutionary constraint (phyloP) add to k-mers, and does CNN attribution sit on conserved non-CpG bases? (experiment W3.2)
#
# Inputs. Notebook 25a (kernel irg-25a-fetch-phylop) queried UCSC phyloP bigWigs remotely (never downloaded) for each 1 kb window (hg38 = GRCh38 coordinates):
#   phyloP 100-way vertebrates (primary, all fetched windows), phyloP 30-way and Zoonomia 241-way mammals (test-chromosome windows only; sensitivity).
# Fetched windows: every test window (chr19-22) plus seeded random subsamples of validation and training windows per biosample (sizes in 25a's protocol.json).
# phyloP 30-way and 241-way exist only for the seeded attribution sample drawn in 25a (balanced by label), so Q2 uses those windows for all three tracks.
# Everything here is trained on that SAME training subsample (so the k-mer baseline is weaker than in notebooks 07-15; only paired differences are interpreted).
# Sign of phyloP is kept (positive = constraint, negative = faster than neutral). Conservation is NEVER a label: it is a feature (Q1) or an evaluation covariate (Q2).
# Thresholds ("conserved") are fitted on TRAINING-chromosome windows only, from the pooled non-CpG base distribution, without using labels.
#
# Q1 (does constraint add to k-mers?). XGBoost, 3 seeds (0-2), notebook-11 selected configuration per biosample, validation early stopping, cap 1,500 trees:
#   A = 6-mer frequencies (4,096)                      B = A + conservation summaries (phyloP 100-way; listed in the code)
#   C = composition (GC, CpG o/e, repeat fraction)     D = C + the same conservation summaries (does constraint add to composition?)
#   E = A + alignment NaN fraction + repeat fraction (no phyloP values; control for alignment coverage and repeat content)
# Evaluation: gain = AUROC(B) - AUROC(A), seed-averaged probabilities, on class-specific test sets: all test positives of one class (PLS, pELS, dELS)
# against ALL test negatives, GC x CpG o/e matched (8 x 8 quantile bins, equal positives and negatives per cell, notebook-08 procedure), plus the pooled
# GC+CpG matched set. 95% intervals: joint window bootstrap (500 replicates) over the test-window universe, so shared negatives are resampled coherently.
#
# PRECOMMITTED READING (written before any run):
#  H1 (prediction): the conservation gain is largest for dELS and smallest for PLS. Rule: in at least 2 of 3 biosamples, gain(dELS) > 0 with 95% CI excluding 0
#     AND the difference gain(dELS) - gain(PLS) is positive with a 95% CI excluding 0.
#  H0: gain(dELS) - gain(PLS) has a CI that includes 0, or is negative, in at least 2 of 3 biosamples. Anything else is reported as "mixed", with sizes.
#  Secondary (no rule): gain of D over C; gain on the pooled matched set; the ordering PLS/pELS/dELS in each biosample; gain of B over E (is it more than
#     alignment coverage and repeat content?); a CpG-robust variant B' that uses only the non-CpG summaries.
#  Interpretive guard: a positive gain shows that constraint carries information the k-mer model lacks within these matched sets; it does not show causal function.
#     The labels (DNase and histone marks) are not independent of repeat content and mappability, so part of any gain may be an alignment or repeat signal (E controls).
#
# Q2 (is attribution mass enriched at conserved non-CpG bases?). Saved notebook-07 ShallowCNN and AttnCNN (seeds 0-2), the attribution sample of test windows (chr19-22) with a valid
#   fetch. Per-base attribution = |gradient x input| summed over the 4 channels, strand-averaged (reverse-complement attribution mapped back to forward
#   coordinates), normalised to sum 1 within the window. Conserved non-CpG base := phyloP100 >= T and not in a reference CG dinucleotide, with
#   T = 90th percentile of the pooled non-CpG phyloP100 distribution over training-subsample windows (label-free). Statistic per window:
#   E = (attribution mass on conserved non-CpG bases) / (fraction of window bases that are conserved non-CpG); windows with no such base are excluded and counted.
#   Null: circular shift of the attribution profile by a random offset in [100, 900) bp, 20 shifts per window (keeps profile shape and autocorrelation,
#   breaks alignment with phyloP). Enrichment ratio R = mean(E_obs) / mean(E_null), window-bootstrap 95% interval.
#  H1q2: for test POSITIVES, R > 1 with the 95% CI excluding 1, for BOTH CNNs, in at least 2 of 3 biosamples. H0q2: otherwise (mixed reported with sizes).
#  Also reported (no rule): R on test negatives; R for conserved CpG bases; R with phyloP 30-way and 241-way (sensitivity to the track).
#  Caveats stated in advance: the shift null does not control local composition (conserved bases correlate with GC and CpG islands); gradient x input is one
#  attribution method with known saturation problems in ReLU/max-pool models; four test chromosomes; training-seed variance not in the intervals; phyloP is a
#  score under a neutral model estimated from alignment, not a measure of function; enrichment shows what the model weights, not what the cell uses.
# No pretrained language models. No external labels.

# %%
import glob, json, os, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2]
B_BOOT = 20 if SMOKE else 500
CAP, ES = (30, 5) if SMOKE else (1500, 50)
BIOS = ["tcell", "k562", "gm12878"]
CLASSES = ["PLS", "pELS", "dELS"]
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def find(name):
    m = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert m, f"missing {name}: {os.listdir('/kaggle/input')}"
    return m[0]


DATA = Path(find("tcell_gc_matched.parquet")).parent
REP = pd.read_parquet(find("repeat_fractions.parquet"))
W = pd.read_parquet(find("windows_phylop100.parquet"))
W = W[W.fetch_ok].copy()
print("device", DEV, "smoke", SMOKE, "windows with valid p100", len(W), flush=True)

# %% [markdown]
# ## Label-free threshold T (training-chromosome windows only) and conservation features

# %%
HCOLS = [f"h{i:02d}" for i in range(60)]
EDGES = np.arange(-20.0, 10.5, 0.5)


def thr_from_hist(H, q=0.9):
    c = np.cumsum(H.sum(0)) / H.sum()
    i = int(np.searchsorted(c, q))
    return i, float(EDGES[i])  # bin index, lower edge of the bin containing the quantile


def add_frac_ge(df, ibin):
    df["frac_ge_T"] = df[HCOLS].values[:, ibin:].sum(1) / df.n_noncpg.clip(lower=1)
    df.loc[df.n_noncpg == 0, "frac_ge_T"] = np.nan
    return df


TR_W = W[W.split == "train"]
assert len(TR_W) > 0 and TR_W.chrom.isin([f"chr{i}" for i in list(range(1, 15)) + ["X", "Y"]]).all()
IBIN, THR100 = thr_from_hist(TR_W[HCOLS].values.astype(np.float64))
W = add_frac_ge(W, IBIN)
print(f"p100 threshold T = {THR100} (bin {IBIN}), from {len(TR_W)} training-chromosome windows, label-free", flush=True)
CONS = ["na_frac", "mean_all", "mean_noncpg", "med_noncpg", "p90_noncpg", "max_noncpg", "min_noncpg", "frac_pos_noncpg", "frac_neg_noncpg", "frac_ge_T"]
CONS_NONCPG = ["mean_noncpg", "med_noncpg", "p90_noncpg", "max_noncpg", "min_noncpg", "frac_pos_noncpg", "frac_neg_noncpg", "frac_ge_T"]

# %% [markdown]
# ## Helpers (as notebooks 08 and 15)

# %%
LUT = np.full(256, -1, dtype=np.int64)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i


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


def cpg_mask(seq):
    a = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
    cg = (a[:-1] == ord("C")) & (a[1:] == ord("G"))
    m = np.zeros(len(a), dtype=bool)
    m[:-1] |= cg
    m[1:] |= cg
    return m


def matched_mask(cols, y, nb, seed=0):
    rng = np.random.default_rng(seed)
    bins = [np.digitize(c, np.quantile(c, np.linspace(0, 1, nb + 1)[1:-1])) for c in cols]
    cell = np.ravel_multi_index(bins, (nb,) * len(cols))
    keep = np.zeros(len(y), dtype=bool)
    for u in np.unique(cell):
        pi, ni = np.where((cell == u) & (y == 1))[0], np.where((cell == u) & (y == 0))[0]
        n = min(len(pi), len(ni))
        if n:
            keep[rng.choice(pi, n, replace=False)] = True
            keep[rng.choice(ni, n, replace=False)] = True
    return keep


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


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
ENC = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    ENC[ord(c)] = i

SEL = {}
for p in glob.glob("/kaggle/input/**/protocol.json", recursive=True):
    j = json.load(open(p))
    if "selected" in j:
        SEL = {b: j["selected"][b]["params"] for b in BIOS}
assert SEL, "notebook-11 protocol.json not found"
print("notebook-11 selected configs:", SEL, flush=True)

# %% [markdown]
# ## Q1: constraint on top of k-mers, by element class (trained on the fetched training subsample)

# %%
def chrom_name(c):
    c = str(c)
    return c if c.startswith("chr") else "chr" + c


def fit(cfg, seed, Xtr, ytr, Xva, yva):
    clf = xgb.XGBClassifier(n_estimators=CAP, tree_method="hist", device=DEV, n_jobs=-1, random_state=seed, early_stopping_rounds=ES, eval_metric="auc", **cfg)
    return clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)


# Variants C and D have 3 and 13 features; the notebook-11 colsample_bytree of 0.1-0.3 (chosen for 4,096 features) would leave one feature per tree, so they use
# colsample_bytree = 1.0 (changed after the smoke run showed D below C; the k-mer variants keep the notebook-11 setting, which gives the 10 conservation columns of B
# only a ~10-30% chance of being offered to each tree: a handicap to B that makes the B-A gain conservative; D-C is not affected).
SMALL = {"C_comp", "D_comp_cons"}
GPU_GUARD_S = 1500  # if the first biosample takes longer than this, later biosamples use 2 seeds (GPU budget of this track is 1.5 h)
VARIANTS = ["A_k6", "B_k6_cons", "C_comp", "D_comp_cons", "E_k6_align_rep", "Bp_k6_cons_noncpg"]
COMPARE = [("B_k6_cons", "A_k6"), ("D_comp_cons", "C_comp"), ("B_k6_cons", "E_k6_align_rep"), ("Bp_k6_cons_noncpg", "A_k6")]
FITS, AUC, GAIN, DIFF, DESC = [], [], [], [], []
for bi, b in enumerate(BIOS):
    if bi == 1 and time.time() - T0 > GPU_GUARD_S and len(SEEDS) > 2:
        SEEDS = SEEDS[:2]
        print("time guard: using seeds", SEEDS, "for the remaining biosamples", flush=True)
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet", columns=["id", "chrom", "start", "end", "split", "classification", "sequence", "gc", "label_binary"])
    d["key"] = d.chrom.map(chrom_name) + ":" + d.start.astype(str) + "-" + d.end.astype(str)
    d = d.merge(W[["key"] + CONS + ["n_noncpg"]], on="key", how="inner", validate="m:1").merge(REP[REP.biosample == b][["id", "rep_frac"]], on="id", how="left", validate="1:1")
    if SMOKE:
        d = d.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 1500), random_state=0))
    d = d.reset_index(drop=True)
    seqs = d.sequence.tolist()
    y = d.label_binary.values.astype(int)
    tr, va, te = [(d.split == s).values for s in ("train", "val", "test")]
    print(f"[{time.time()-T0:.0f}s] {b}: train {tr.sum()} val {va.sum()} test {te.sum()}; classes in test positives: {d[te & (y == 1)].classification.value_counts().to_dict()}", flush=True)
    K6 = kmer_features(seqs, 6)
    oe = cpg_oe(seqs)
    gc = d.gc.values.astype(np.float32)
    comp = np.stack([gc, oe, d.rep_frac.values.astype(np.float32)], 1)
    cons = d[CONS].values.astype(np.float32)
    cons_nc = d[CONS_NONCPG].values.astype(np.float32)
    na_rep = np.stack([d.na_frac.values, d.rep_frac.values], 1).astype(np.float32)
    FEATS = {"A_k6": K6, "B_k6_cons": np.hstack([K6, cons]), "C_comp": comp, "D_comp_cons": np.hstack([comp, cons]), "E_k6_align_rep": np.hstack([K6, comp, na_rep]),
             "Bp_k6_cons_noncpg": np.hstack([K6, cons_nc])}
    P = {}
    for v in VARIANTS:
        X = FEATS[v]
        for s in SEEDS:
            t1 = time.time()
            clf = fit({**SEL[b], "colsample_bytree": 1.0} if v in SMALL else SEL[b], s, X[tr], y[tr], X[va], y[va])
            P[(v, s)] = clf.predict_proba(X[te])[:, 1]
            FITS.append({"biosample": b, "variant": v, "seed": s, "auroc_val": float(clf.best_score), "best_iteration": int(clf.best_iteration), "seconds": round(time.time() - t1),
                         "hit_cap": int(clf.best_iteration) >= CAP - 5})
        pd.DataFrame(FITS).to_csv(OUT / "q1_fits.csv", index=False)
        print(f"[{time.time()-T0:.0f}s] {b} {v}: val AUROC {np.mean([r['auroc_val'] for r in FITS if r['biosample']==b and r['variant']==v]):.4f}", flush=True)
    ens = {v: np.mean([P[(v, s)] for s in SEEDS], axis=0) for v in VARIANTS}
    yt, cls = y[te], d.classification.values[te]
    gct, oet = gc[te], oe[te]
    # sets: all negatives plus the positives of one class (or all classes), matched on GC x CpG o/e
    sets = {}
    for name, pos in [("pooled", np.ones(len(yt), dtype=bool))] + [(c, cls == c) for c in CLASSES]:
        sub = (yt == 0) | ((yt == 1) & pos)
        idx = np.where(sub)[0]
        mk = matched_mask([gct[idx], oet[idx]], yt[idx], 8)
        sets[name] = np.zeros(len(yt), dtype=bool)
        sets[name][idx[mk]] = True
    for name, mk in sets.items():
        for v in VARIANTS:
            AUC.append({"biosample": b, "set": name, "variant": v, "n_pos": int(yt[mk].sum()), "n_neg": int((1 - yt[mk]).sum()), "auroc_ensemble": float(fast_auc(yt[mk], ens[v][mk])),
                        "auroc_seed_mean": float(np.mean([fast_auc(yt[mk], P[(v, s)][mk]) for s in SEEDS]))})
    pd.DataFrame(AUC).to_csv(OUT / "q1_auc.csv", index=False)
    # joint window bootstrap over the test universe
    rng = np.random.default_rng(11)
    n = len(yt)
    boot = {(nm, a, c): [] for nm in sets for a, c in COMPARE}
    for _ in range(B_BOOT):
        j = rng.integers(0, n, n)
        for nm, mk in sets.items():
            jj = j[mk[j]]
            A = {v: fast_auc(yt[jj], ens[v][jj]) for v in VARIANTS}
            for a, c in COMPARE:
                boot[(nm, a, c)].append(A[a] - A[c])
    for nm, mk in sets.items():
        for a, c in COMPARE:
            pt = fast_auc(yt[mk], ens[a][mk]) - fast_auc(yt[mk], ens[c][mk])
            lo, hi = np.nanpercentile(boot[(nm, a, c)], [2.5, 97.5])
            GAIN.append({"biosample": b, "set": nm, "a": a, "b": c, "gain": float(pt), "ci_lo": float(lo), "ci_hi": float(hi), "excludes0": bool(lo > 0 or hi < 0)})
    for a, c in COMPARE:
        for c1, c2 in [("dELS", "PLS"), ("dELS", "pELS"), ("pELS", "PLS")]:
            g1 = [g["gain"] for g in GAIN if g["biosample"] == b and g["set"] == c1 and g["a"] == a and g["b"] == c][0]
            g2 = [g["gain"] for g in GAIN if g["biosample"] == b and g["set"] == c2 and g["a"] == a and g["b"] == c][0]
            bd = np.array(boot[(c1, a, c)]) - np.array(boot[(c2, a, c)])
            lo, hi = np.nanpercentile(bd, [2.5, 97.5])
            DIFF.append({"biosample": b, "comparison": f"{a}-{c}", "class1": c1, "class2": c2, "diff_of_gains": float(g1 - g2), "ci_lo": float(lo), "ci_hi": float(hi), "excludes0": bool(lo > 0 or hi < 0)})
    pd.DataFrame(GAIN).to_csv(OUT / "q1_gain.csv", index=False)
    pd.DataFrame(DIFF).to_csv(OUT / "q1_gain_diff.csv", index=False)
    # descriptive: conservation summaries by label and class (all fetched windows of this biosample)
    for (lab, cl), g in d.groupby(["label_binary", "classification"]):
        DESC.append({"biosample": b, "label": int(lab), "classification": cl, "n": len(g), "median_mean_noncpg": float(g.mean_noncpg.median()), "median_na_frac": float(g.na_frac.median()),
                     "median_frac_ge_T": float(g.frac_ge_T.median()), "median_rep_frac": float(g.rep_frac.median()), "median_gc": float(g.gc.median())})
    pd.DataFrame(DESC).to_csv(OUT / "q1_descriptive.csv", index=False)
    del FEATS, K6, P

G = pd.DataFrame(GAIN)
D_ = pd.DataFrame(DIFF)
passes, h0 = 0, 0
for b in BIOS:
    g = G[(G.biosample == b) & (G.set == "dELS") & (G.a == "B_k6_cons") & (G.b == "A_k6")].iloc[0]
    df_ = D_[(D_.biosample == b) & (D_.comparison == "B_k6_cons-A_k6") & (D_.class1 == "dELS") & (D_.class2 == "PLS")].iloc[0]
    ok = bool(g.ci_lo > 0 and df_.ci_lo > 0)
    bad = bool(df_.ci_lo <= 0)
    passes += ok
    h0 += bad
    print(f"Q1 rule {b}: gain dELS {g.gain:+.4f} [{g.ci_lo:+.4f},{g.ci_hi:+.4f}]; dELS-PLS {df_.diff_of_gains:+.4f} [{df_.ci_lo:+.4f},{df_.ci_hi:+.4f}] -> {'pass' if ok else 'no'}", flush=True)
Q1_VERDICT = "H1" if passes >= 2 else ("H0" if h0 >= 2 else "mixed")
print("Q1 verdict:", Q1_VERDICT, f"(biosamples passing H1: {passes}/3; with CI of diff including 0 or negative: {h0}/3)", flush=True)

# %% [markdown]
# ## Q2: attribution mass at conserved non-CpG bases (saved notebook-07 CNNs, seeds 0-2)

# %%
def thr_track(name):
    h = pd.read_parquet(find(name))
    return thr_from_hist(h[HCOLS].values.astype(np.float64))


KEYS = pd.read_parquet(find("test_windows_keys.parquet"))
AK = pd.read_parquet(find("attr_windows_keys.parquet"))
AIDX = {k: i for i, k in enumerate(AK.key)}
PB = {"p100": np.load(find("perbase_p100_test.npy"), mmap_mode="r"), "p30": np.load(find("perbase_p30_attr.npy"), mmap_mode="r"), "p241": np.load(find("perbase_p241_attr.npy"), mmap_mode="r")}
THR = {"p100": THR100, "p30": thr_track("windows_p30_trainsub.parquet")[1], "p241": thr_track("windows_p241_trainsub.parquet")[1]}
print("thresholds (90th percentile of non-CpG values on training-chromosome windows):", THR, flush=True)
KIDX = {k: i for i, k in enumerate(KEYS.key)}
VALID = set(W.key)


def attribution(model, X):
    """|gradient x input| summed over channels, strand-averaged, normalised to sum 1 per window. X: LongTensor (B, L)."""
    model.eval()
    outs = []
    for i in range(0, len(X), 256):
        xb = X[i : i + 256].to(DEV).long()
        a = []
        for rc in (False, True):
            xi = revcomp(xb) if rc else xb
            oh = onehot_batch(xi).requires_grad_(True)
            model(oh).sum().backward()
            at = (oh.grad * oh).abs().sum(1).detach()
            a.append(at.flip(-1) if rc else at)
        s = a[0] + a[1]
        outs.append((s / s.sum(1, keepdim=True).clamp_min(1e-12)).float().cpu().numpy())
    return np.concatenate(outs)


def enrichment(A, mask, rng, nshift=20, B=B_BOOT):
    """A: (N, L) attribution; mask: (N, L) bool. E = mass on mask / fraction of bases on mask; circular-shift null."""
    keep = mask.sum(1) > 0
    A, M = A[keep], mask[keep]
    frac = M.mean(1)
    eo = (A * M).sum(1) / frac
    N, L = A.shape
    en = np.zeros(N)
    for _ in range(nshift):
        sh = rng.integers(100, 900, N)
        idx = (np.arange(L)[None, :] - sh[:, None]) % L
        en += (np.take_along_axis(A, idx, 1) * M).sum(1) / frac
    en /= nshift
    br = np.random.default_rng(5)
    rs = []
    for _ in range(B):
        j = br.integers(0, N, N)
        rs.append(eo[j].mean() / en[j].mean())
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return {"n_windows": int(N), "n_excluded_no_mask_bases": int((~keep).sum()), "mean_E_obs": float(eo.mean()), "mean_E_null": float(en.mean()), "R": float(eo.mean() / en.mean()),
            "ci_lo": float(lo), "ci_hi": float(hi), "excludes1": bool(lo > 1 or hi < 1)}


ENR = []
for b in BIOS:
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet", columns=["chrom", "start", "end", "split", "sequence", "label_binary"])
    d = d[d.split == "test"].copy()
    d["key"] = d.chrom.map(chrom_name) + ":" + d.start.astype(str) + "-" + d.end.astype(str)
    d = d[d.key.isin(set(AK[AK.biosample == b].key)) & d.key.isin(KIDX) & d.key.isin(VALID)].reset_index(drop=True)  # attribution sample drawn in 25a (seeded, balanced by label)
    idx_of = {"p100": np.array([KIDX[k] for k in d.key]), "p30": np.array([AIDX[k] for k in d.key]), "p241": np.array([AIDX[k] for k in d.key])}
    X = torch.from_numpy(np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in d.sequence]))
    a_cpg = np.stack([cpg_mask(s) for s in d.sequence])
    ATT = {}
    for name, cls in CNNS.items():
        acc = 0
        for s in SEEDS:
            mod = cls().to(DEV)
            mod.load_state_dict(torch.load(find(f"{b}_{name}_s{s}.pt"), map_location=DEV))
            acc = acc + attribution(mod, X)
        ATT[name] = acc / len(SEEDS)
    print(f"[{time.time()-T0:.0f}s] {b}: attribution computed for {len(d)} windows", flush=True)
    for track in ("p100", "p30", "p241"):
        V = np.stack([np.asarray(PB[track][i], dtype=np.float32) for i in idx_of[track]])
        ok = ~np.isnan(V)
        for mname, mk in {"conserved_noncpg": (V >= THR[track]) & ~a_cpg & ok, "conserved_cpg": (V >= THR[track]) & a_cpg & ok}.items():
            for lab, lname in ((1, "positives"), (0, "negatives")):
                sel_l = d.label_binary.values == lab
                for cname in CNNS:
                    r = enrichment(ATT[cname][sel_l], mk[sel_l], np.random.default_rng(3))
                    ENR.append({"biosample": b, "track": track, "mask": mname, "windows": lname, "model": cname, "threshold": THR[track], "frac_bases_in_mask": float(mk[sel_l].mean()), **r})
        pd.DataFrame(ENR).to_csv(OUT / "q2_enrichment.csv", index=False)
    del ATT

E = pd.DataFrame(ENR)
ok_b = 0
for b in BIOS:
    r = E[(E.biosample == b) & (E.track == "p100") & (E["mask"] == "conserved_noncpg") & (E.windows == "positives")]
    both = bool(((r.R > 1) & (r.ci_lo > 1)).all() and len(r) == 2)
    ok_b += both
    print("Q2", b, {x.model: f"R={x.R:.3f} [{x.ci_lo:.3f},{x.ci_hi:.3f}]" for x in r.itertuples()}, "->", "pass" if both else "no", flush=True)
Q2_VERDICT = "H1q2" if ok_b >= 2 else "H0q2"
print("Q2 verdict:", Q2_VERDICT, f"({ok_b}/3 biosamples with both CNNs R>1 and CI excluding 1)", flush=True)

json.dump({"q1_verdict": Q1_VERDICT, "q2_verdict": Q2_VERDICT, "thresholds_p90_noncpg_train": THR, "cons_features": CONS, "variants": VARIANTS, "seeds": SEEDS, "cap": CAP, "early_stopping": ES,
           "configs": SEL, "bootstrap": B_BOOT, "smoke": SMOKE, "xgboost": xgb.__version__, "torch": torch.__version__, "runtime_s": round(time.time() - T0)},
          open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
