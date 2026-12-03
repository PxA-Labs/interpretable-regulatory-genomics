# %% [markdown]
# # 19 - Specificity under composition control (W2.1)
#
# Question (from `docs/research/novelty_and_next_experiments.md`, W2.1): inside a fixed element class (dELS first, then PLS and pELS), can sequence
# separate biosample-specific cCREs from cCREs active in all three biosamples (T cell, K562, GM12878), once matched on GC, CpG obs/exp and repeat
# fraction (length is fixed at 1,000 bp)? Plus a pairwise "which biosample" task between biosample-specific elements, and a lineage-motif ablation.
#
# DESIGN (fixed before the run)
#  * Membership: an element of biosample X is "in" biosample B if its ENCODE cCRE accession is a positive of B in the packaged tables.
#    "Adjacent" elements (their 1 kb window overlaps a positive of B by at least 1 bp, but the accession differs) are ambiguous and are EXCLUDED
#    from every group in which they would count as absent from B ("exclude adjacent cCREs").
#  * Definitions, all within one class c and one biosample X (the sensitivity analysis; the primary one is D1):
#      D1 (strict)   positive = only in X (absent from both others, no adjacent element);        negative = in all 3
#      D2 (loose)    positive = absent from at least one other biosample and nothing ambiguous;  negative = in all 3
#      D3 (vs any)   positive = only in X;                                                       negative = in X and at least one other biosample
#    PAIR: biosample A vs biosample B, positive = only-in-A elements of class c, negative = only-in-B elements of class c.
#    A wider ENCODE biosample panel is not used here (not packaged); the results are conditional on three biosamples.
#  * Splits are the packaged chromosome splits (train / val / test = chr19-22). NO downsampling happens before splitting: models train on all
#    available rows with class weighting. Evaluation sets (test chromosomes only): `full` (natural base rate), `gc_cpg_matched` (8x8 quantile
#    cells of GC and CpG obs/exp, as notebooks 08/13/14) and `gc_cpg_rep_matched` (adds 6 repeat-fraction bins). Base rate and AUPRC are reported
#    for every row, with AUPRC minus base rate (AUPRC of a no-skill score equals the base rate).
#  * Models: composition-only logistic regression (GC, CpG obs/exp, repeat fraction), XGBoost on 6-mer frequencies, ShallowCNN trained on the
#    task (D1 and PAIR only), and the SAVED notebook-11 XGBoost and notebook-07 ShallowCNN "is a cCRE in X" models applied zero-shot.
#  * Uncertainty: 95% intervals from a window bootstrap and a chromosome-cluster bootstrap (resample the test chromosomes) as in notebooks 13/14.
#    Only four test chromosomes exist, so chromosome intervals are coarse by construction.
#
# PRECOMMITTED PREDICTIONS (from the W2.1 definition; written before any run)
#  (a) Specificity beats composition: on D1, class dELS, `gc_cpg_matched` set, XGBoost-6-mer AUPRC minus composition-only AUPRC is at least 0.03
#      with the chromosome-cluster 95% interval lower bound above 0, in at least 2 of the 3 biosamples.
#  (b) Pairwise difficulty follows lineage distance (K562 is myeloid/erythroid, GM12878 and T cell are lymphoid): on PAIR, class dELS, XGBoost-6-mer,
#      `gc_cpg_matched` set, AUROC(K562 vs T cell) > AUROC(GM12878 vs T cell) AND AUROC(K562 vs GM12878) > AUROC(GM12878 vs T cell), each difference
#      with chromosome-cluster 95% interval lower bound above 0.
#
# DECISION RULE
#  H1 (specificity is learnable beyond composition): prediction (a) holds.   H0: it does not.
#   (a) holds in 2-3 biosamples -> "supported"; in exactly 1 -> "mixed"; in 0 -> "falsified" (composition-only is as good as sequence models).
#   (b) both differences clear -> "supported"; exactly one -> "partial"; none -> "falsified" (pairwise difficulty does not track lineage distance).
#  Verdicts are computed in this notebook from the tables and written to verdict.json. A failed prediction is reported literally. Cells with fewer
#  than 30 test positives or negatives, or fewer than 50 training positives or negatives, are skipped and listed.
#  Lineage-motif ablation (supporting analysis, no verdict): in only-in-X dELS test elements, JASPAR 2024 hits of the lineage motifs of each
#  biosample (K562: GATA1, TAL1; GM12878: SPI1, EBF1, PAX5; T cell: TCF7, LEF1, RUNX1-3) are composition-preserving shuffled, and the drop in the
#  task model's logit score is compared with the same number and width of shuffled windows at random non-hit positions (permutation null of the
#  mean drop; one-sided p). Matching threshold: relative PWM score >= 0.85. The reading "own-lineage motifs carry specificity" needs the own-lineage
#  drop to exceed the random null and the other lineages' drops, in the same biosample.
# No pretrained language models. Training uses only train/val chromosomes; test chromosomes are never used for fitting or model selection.
#
# AMENDMENT 1 (written after smoke v1 and BEFORE any full run; the smoke run produced membership counts and a code check, no result is used)
#  Smoke v1 (15% subsample) showed two feasibility problems that make the design above unevaluable as written; both are fixed here, and the original
#  wording is kept above for the record:
#   1. Adjacency rule. "Overlaps another biosample's cCRE by at least 1 bp" excluded 57-74% of all elements (about 2,200 of 3,000 T-cell positives), because
#      1 kb windows around neighbouring registry elements touch. The primary rule is now: an element is adjacent-ambiguous if a different-accession cCRE of
#      the other biosample has its centre within 500 bp (the two 1 kb windows overlap by at least 50%). The any-bp rule is kept as sensitivity D4.
#   2. Too few test negatives. The all-3 dELS group is only about 2-3% of dELS (about 230 elements per biosample in total), i.e. about 15-25 on the four
#      test chromosomes, so the original "30 test elements" floor would skip the primary cells. Evaluation is therefore out-of-fold over ALL chromosomes:
#      5 chromosome folds (fold 0 = packaged test chr19-22; the other chromosomes split into 4 folds balanced by element count); for fold k the models
#      train on the other folds, are early-stopped on fold (k+1) mod 5 and score fold k, so every element is scored once by a model that never saw its
#      chromosome. Chromosome-cluster bootstrap then resamples about 23 chromosomes instead of 4. Predictions (a) and (b) and the decision rule are
#      unchanged in wording and are evaluated on this out-of-fold pooled scope ("oof_all_chroms"). The packaged-test scope ("chr19_22", fold-0 rows only)
#      is reported alongside; the saved notebook-07/11 models were trained on the other chromosomes and are therefore scored on chr19-22 only.
#      Task floor: at least 60 positives and 60 negatives over all chromosomes; matched sets need at least 10 of each class.
#   Budget changes: ShallowCNN is trained only for dELS tasks (D1 and PAIR); D2-D4 use one XGBoost seed; D1/PAIR use up to 3 seeds; sensitivity tasks
#   D2-D4 are dropped (and listed in skipped.csv) if the run passes 70 minutes; ShallowCNN uses 2 seeds, at most 15 epochs, patience 3; B = 200 bootstrap replicates.

# %%
import glob, json, os, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2]
SAVED_SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
B_BOOT = 10 if SMOKE else 200
R_NULL = 3 if SMOKE else 40
CNN_EPOCHS = 2 if SMOKE else 15
POS_CAP = 15000 if SMOKE else None  # smoke: subsample positives per table
BIOS = ["tcell", "k562", "gm12878"]
CLASSES = ["dELS", "PLS", "pELS"]
MIN_TOTAL = 60  # a task needs at least this many positives and negatives over all chromosomes
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)


def find(name):
    m = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert m, f"missing {name}: attach its source"
    return m[0]


DATA = Path(find("tcell_gc_matched.parquet")).parent
REP = pd.read_parquet(find("repeat_fractions.parquet"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, "smoke", SMOKE, "data", DATA)

# %% [markdown]
# ## Helpers (features, matching, metrics identical to notebooks 08/13/14)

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


def matched_mask3(gc, oe, rep, y, seed=0):
    """GC and CpG in 8 quantile bins each, repeat fraction in 6 bins."""
    rng = np.random.default_rng(seed)
    bins = [np.digitize(c, np.quantile(c, np.linspace(0, 1, nb + 1)[1:-1])) for c, nb in ((gc, 8), (oe, 8), (rep, 6))]
    cell = np.ravel_multi_index(bins, (8, 8, 6))
    keep = np.zeros(len(y), dtype=bool)
    for u in np.unique(cell):
        pi, ni = np.where((cell == u) & (y == 1))[0], np.where((cell == u) & (y == 0))[0]
        n = min(len(pi), len(ni))
        if n:
            keep[rng.choice(pi, n, replace=False)] = True
            keep[rng.choice(ni, n, replace=False)] = True
    return keep


def fast_auc(y, p):
    from scipy.stats import rankdata

    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fast_ap(y, p):
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-p, kind="stable")
    ys = y[o]
    tp = np.cumsum(ys)
    return float((tp / np.arange(1, len(ys) + 1))[ys == 1].mean())


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class ShallowCNN(nn.Module):
    def __init__(self, n_filters=128, k=15):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        return self.fc(self.drop(F.relu(self.conv(x)).amax(-1))).squeeze(-1)


def onehot_batch(idx):
    return F.one_hot(idx.clamp(max=4), 5)[..., :4].float().permute(0, 2, 1)


def revcomp(idx):
    return torch.where(idx < 4, 3 - idx, idx).flip(-1)


@torch.no_grad()
def cnn_predict_enc(model, E):
    model.eval()
    X = torch.from_numpy(E)
    ps = []
    for i in range(0, len(X), 1024):
        xb = X[i : i + 1024].to(DEV).long()
        ps.append(((torch.sigmoid(model(onehot_batch(xb))) + torch.sigmoid(model(onehot_batch(revcomp(xb))))) / 2).float().cpu())
    return torch.cat(ps).numpy()


def encode(seqs):
    return np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


def _xdev():
    try:
        Xs = np.random.rand(200, 8).astype("float32")
        xgb.XGBClassifier(n_estimators=2, device="cuda", tree_method="hist").fit(Xs, (Xs[:, 0] > 0.5).astype(int))
        return "cuda"
    except Exception as e:  # noqa: BLE001
        print("xgboost GPU unavailable, CPU:", str(e)[:100])
        return "cpu"


XDEV = _xdev()


def train_xgb(Xtr, ytr, Xva, yva, seed):
    w = np.where(ytr == 1, len(ytr) / (2 * max(ytr.sum(), 1)), len(ytr) / (2 * max(len(ytr) - ytr.sum(), 1)))
    if Xva is None:  # validation fold too small for early stopping: fixed number of trees
        clf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.08, max_depth=6, subsample=0.8, colsample_bytree=0.5, tree_method="hist", device=XDEV,
                                n_jobs=-1, random_state=seed)
        return clf.fit(Xtr, ytr, sample_weight=w, verbose=False)
    wv = np.where(yva == 1, len(yva) / (2 * max(yva.sum(), 1)), len(yva) / (2 * max(len(yva) - yva.sum(), 1)))
    clf = xgb.XGBClassifier(n_estimators=400, learning_rate=0.08, max_depth=6, subsample=0.8, colsample_bytree=0.5, tree_method="hist", device=XDEV,
                            n_jobs=-1, random_state=seed, early_stopping_rounds=30, eval_metric="logloss")
    clf.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], sample_weight_eval_set=[wv], verbose=False)
    return clf


def train_cnn(Etr, ytr, Eva, yva, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ShallowCNN().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    pw = torch.tensor(max(len(ytr) - ytr.sum(), 1) / max(ytr.sum(), 1), dtype=torch.float32, device=DEV)
    Xt, yt = torch.from_numpy(Etr), torch.from_numpy(ytr.astype(np.float32))
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(len(Xt))
        for i in range(0, len(perm), 128):
            b = perm[i : i + 128]
            xb = Xt[b].to(DEV).long()
            flip = torch.rand(len(b), device=DEV) < 0.5
            xb = torch.where(flip[:, None], revcomp(xb), xb)
            loss = F.binary_cross_entropy_with_logits(m(onehot_batch(xb)), yt[b].to(DEV), pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ap = fast_ap(yva, cnn_predict_enc(m, Eva)) if yva is not None else float(ep)
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    m.load_state_dict(best_state)
    return m


# %% [markdown]
# ## Data, membership groups and adjacency exclusion

# %%
T = {}
for b in BIOS:
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet")
    d = d[d.label_binary == 1].merge(REP[REP.biosample == b][["id", "rep_frac"]], on="id", how="left", validate="1:1").reset_index(drop=True)
    T[b] = d
POSACC = {b: set(T[b].accession) for b in BIOS}
n_full = {b: len(T[b]) for b in BIOS}
if POS_CAP:
    for b in BIOS:
        T[b] = T[b].sample(min(len(T[b]), POS_CAP), random_state=0).reset_index(drop=True)
print("positives per table:", n_full, "| used:", {b: len(T[b]) for b in BIOS})
print("classes:", {b: T[b].classification.value_counts().to_dict() for b in BIOS})
for b in BIOS:
    assert T[b].rep_frac.notna().all(), f"repeat fraction missing for {b}"


def overlap_any(q, ref, max_center_dist=None):
    """bool per row of q: some ref window overlaps it. max_center_dist=None: any bp. max_center_dist=500: windows of 1,000 bp overlap by >= 50%
    (centres within 500 bp). Frames have chrom,start,end; all windows are 1,000 bp."""
    flag = np.zeros(len(q), dtype=bool)
    for c, g in q.groupby("chrom"):
        r = ref[ref.chrom == c].sort_values("start")
        if r.empty:
            continue
        v = np.zeros(len(g), dtype=bool)
        if max_center_dist is None:
            ps, pe = r.start.values, r.end.values
            cm = np.maximum.accumulate(pe)
            hi = np.searchsorted(ps, g.end.values, side="left")  # reference windows starting before the query end
            ok = hi > 0
            v[ok] = cm[hi[ok] - 1] > g.start.values[ok]
        else:
            rc = np.sort((r.start.values + r.end.values) // 2)
            qc = (g.start.values + g.end.values) // 2
            lo = np.searchsorted(rc, qc - max_center_dist, side="left")
            hi = np.searchsorted(rc, qc + max_center_dist, side="right")
            v = hi > lo
        flag[q.index.get_indexer(g.index)] = v
    return flag


FULLPOS = {b: pd.read_parquet(DATA / f"{b}_gc_matched.parquet", columns=["chrom", "start", "end", "label_binary"]).query("label_binary==1") for b in BIOS}
MEMBER = []
for X in BIOS:
    P = T[X]
    others = [o for o in BIOS if o != X]
    inn, absent, absent_any = {}, {}, {}
    for o in others:
        inn[o] = P.accession.isin(POSACC[o]).values
        absent[o] = ~inn[o] & ~overlap_any(P, FULLPOS[o], 500)  # clean absence: no different-accession element with >= 50% window overlap
        absent_any[o] = ~inn[o] & ~overlap_any(P, FULLPOS[o], None)  # sensitivity: no overlap at all
    amb = np.zeros(len(P), dtype=bool)
    for o in others:
        amb |= ~inn[o] & ~absent[o]
    all3 = np.all([inn[o] for o in others], axis=0)
    only = np.all([absent[o] for o in others], axis=0)
    any_in = np.any([inn[o] for o in others], axis=0)
    P["g_all3"] = all3
    P["g_only"] = only
    P["g_only_any"] = np.all([absent_any[o] for o in others], axis=0)
    P["g_d2pos"] = np.any([absent[o] for o in others], axis=0) & ~amb & ~all3
    P["g_d3neg"] = any_in & ~amb
    P["g_amb"] = amb
    P["oe"] = cpg_oe(P.sequence.tolist())
    MEMBER.append({"biosample": X, "n_pos": len(P), "all3": int(all3.sum()), "only": int(only.sum()), "only_anybp_rule": int(P.g_only_any.sum()),
                   "ambiguous_adjacent_excluded": int(amb.sum()),
                   **{f"{c}_{g}": int((P.classification == c).values[P[g]].sum()) for c in CLASSES for g in ("g_all3", "g_only", "g_only_any")}})
pd.DataFrame(MEMBER).to_csv(OUT / "membership_counts.csv", index=False)
print(pd.DataFrame(MEMBER).to_string())
FEAT = {b: kmer_features(T[b].sequence.tolist(), 6) for b in BIOS}
ENCD = {b: encode(T[b].sequence.tolist()) for b in BIOS}
print(f"[{time.time()-T0:.0f}s] groups and features done", flush=True)

# %% [markdown]
# ## Saved "is a cCRE in X" models, scored zero-shot on test windows

# %%


SAV = {}  # (model biosample m, table biosample b) -> {"xgb": logit array, "cnn": logit array} (NaN outside test)
SAVED_FOUND = True
for m in BIOS:
    xg, cn = [], []
    for s in SAVED_SEEDS:
        w = glob.glob(f"/kaggle/input/**/{m}_xgb_k6_wide_s{s}.ubj", recursive=True)
        c = glob.glob(f"/kaggle/input/**/{m}_shallow_cnn_s{s}.pt", recursive=True)
        assert w and c, f"missing saved model {m} s{s}"
        xm = xgb.XGBClassifier()
        xm.load_model(w[0])
        xg.append(xm)
        cm = ShallowCNN().to(DEV)
        cm.load_state_dict(torch.load(c[0], map_location=DEV))
        cn.append(cm)
    for b in BIOS:
        te = np.where((T[b].split == "test").values)[0]
        sx, sc = np.full(len(T[b]), np.nan), np.full(len(T[b]), np.nan)
        sx[te] = logit(np.mean([x.predict_proba(FEAT[b][te])[:, 1] for x in xg], axis=0))
        sc[te] = logit(np.mean([cnn_predict_enc(c, ENCD[b][te]) for c in cn], axis=0))
        SAV[(m, b)] = {"xgb": sx, "cnn": sc}
print(f"[{time.time()-T0:.0f}s] saved models scored", flush=True)

# %% [markdown]
# ## Tasks

# %%
def task_parts(kind, cls, X=None, A=None, B=None):
    """list of (biosample, row-index array, label)."""
    if kind == "PAIR":
        ia = np.where((T[A].classification == cls).values & T[A].g_only.values)[0]
        ib = np.where((T[B].classification == cls).values & T[B].g_only.values)[0]
        return [(A, ia, 1), (B, ib, 0)]
    P = T[X]
    c = (P.classification == cls).values
    pos = {"D1": P.g_only, "D2": P.g_d2pos, "D3": P.g_only, "D4": P.g_only_any}[kind].values & c
    neg = {"D1": P.g_all3, "D2": P.g_all3, "D3": P.g_d3neg, "D4": P.g_all3}[kind].values & c
    return [(X, np.where(pos)[0], 1), (X, np.where(neg)[0], 0)]


def assemble(parts):
    cols = {k: [] for k in ("b", "i", "y")}
    for b, idx, y in parts:
        cols["b"] += [b] * len(idx)
        cols["i"].append(idx)
        cols["y"].append(np.full(len(idx), y))
    return np.array(cols["b"]), np.concatenate(cols["i"]), np.concatenate(cols["y"])


def gather(b_arr, i_arr, getter):
    return np.concatenate([getter(b)[i_arr[b_arr == b]] for b in BIOS]) if len(i_arr) else np.array([])


def column(b_arr, i_arr, name):
    out = np.empty(len(i_arr), dtype=object if name in ("id", "chrom", "split", "sequence") else np.float64)
    for b in BIOS:
        mk = b_arr == b
        out[mk] = T[b][name].values[i_arr[mk]]
    return out


def rows_matrix(b_arr, i_arr, store):
    out = np.zeros((len(i_arr),) + store[BIOS[0]].shape[1:], dtype=store[BIOS[0]].dtype)
    for b in BIOS:
        mk = b_arr == b
        out[mk] = store[b][i_arr[mk]]
    return out


TASKS = []
for cls in CLASSES:
    for X in BIOS:
        TASKS.append({"kind": "D1", "cls": cls, "X": X, "name": f"D1_{cls}_{X}"})
    for A, B in (("k562", "tcell"), ("gm12878", "tcell"), ("k562", "gm12878")):
        TASKS.append({"kind": "PAIR", "cls": cls, "A": A, "B": B, "name": f"PAIR_{cls}_{A}_vs_{B}"})
for cls in CLASSES:  # sensitivity definitions last, so that the wall-clock guard can only drop these
    for X in BIOS:
        for kind in ("D2", "D3", "D4"):
            TASKS.append({"kind": kind, "cls": cls, "X": X, "name": f"{kind}_{cls}_{X}"})

# chromosome folds for out-of-fold (OOF) evaluation: fold 0 = the packaged test chromosomes (chr19-22); the other chromosomes are split into 4 folds
# balanced by positive count. For fold k the models are trained on the other folds, early-stopped on fold (k+1) mod 5 and scored on fold k.
chrom_n = pd.concat([T[b][["chrom", "split"]] for b in BIOS]).groupby("chrom").agg(n=("split", "size"), split=("split", "first"))
test_chroms = sorted(chrom_n.index[chrom_n.split == "test"])
assert test_chroms, "no test chromosomes"
FOLD_OF = {c: 0 for c in test_chroms}
load = [0] * 4
for c in chrom_n.drop(index=test_chroms).sort_values("n", ascending=False).index:
    k = int(np.argmin(load))
    load[k] += int(chrom_n.loc[c, "n"])
    FOLD_OF[c] = k + 1
print("test chromosomes (fold 0):", test_chroms, "| fold loads:", load)
NF = 5

MODELS_KEEP = {}  # X -> fold-0 models of D1 dELS (used by the ablation)
RES, SKIP, PREDS, COUNTS = [], [], [], []
rng_b = np.random.default_rng(11)
TIME_GUARD_S = 100000 if SMOKE else 4200  # sensitivity tasks (D2-D4) are dropped, and listed, after this many seconds


def ci(v):
    v = np.asarray([x for x in v if not np.isnan(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 20 else (np.nan, np.nan)


def boot_task(y, S, chrom, idx, B, rng):
    """Window (stratified by y) and chromosome-cluster bootstrap. Returns {kind: [ {model: (auroc, auprc)} ]}."""
    out = {"window": [], "chrom": []}
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    chs = np.unique(chrom[idx])
    by_c = {c: idx[chrom[idx] == c] for c in chs}
    for _ in range(B):
        j = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        out["window"].append({m: (fast_auc(y[j], S[m][j]), fast_ap(y[j], S[m][j])) for m in S})
        cc = rng.choice(chs, len(chs))
        j = np.concatenate([by_c[c] for c in cc])
        if 0 < y[j].sum() < len(j):
            out["chrom"].append({m: (fast_auc(y[j], S[m][j]), fast_ap(y[j], S[m][j])) for m in S})
    return out


def fit_fold(Xk, Ee, y, tr, va, seed_list, need_cnn):
    """train the XGBoost (and ShallowCNN) seeds for one fold; returns (xgb list, cnn list)."""
    have_val = min(int(y[va].sum()), int(len(y[va]) - y[va].sum())) >= 5
    xs, cn = [], []
    for s in seed_list:
        xs.append(train_xgb(Xk[tr], y[tr], Xk[va], y[va], s) if have_val else train_xgb(Xk[tr], y[tr], None, None, s))
    if need_cnn:
        for s in seed_list[:2]:
            cn.append(train_cnn(Ee[tr], y[tr], Ee[va] if have_val else None, y[va] if have_val else None, s, CNN_EPOCHS))
    return xs, cn


for t in TASKS:
    if t["kind"] in ("D2", "D3", "D4") and time.time() - T0 > TIME_GUARD_S:
        SKIP.append({"task": t["name"], "reason": "wall-clock guard"})
        continue
    parts = task_parts(t["kind"], t["cls"], t.get("X"), t.get("A"), t.get("B"))
    b_arr, i_arr, y = assemble(parts)
    chrom = column(b_arr, i_arr, "chrom")
    fold = np.array([FOLD_OF[c] for c in chrom])
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    COUNTS.append({"task": t["name"], "n_pos": n1, "n_neg": n0, **{f"fold{k}_{n}": int(((fold == k) & (y == v)).sum()) for k in range(NF) for n, v in (("pos", 1), ("neg", 0))}})
    if min(n1, n0) < MIN_TOTAL:
        SKIP.append({"task": t["name"], "reason": f"total pos/neg {n1}/{n0} < {MIN_TOTAL}"})
        print("skip", t["name"], n1, n0)
        continue
    gc, oe, rep = column(b_arr, i_arr, "gc"), column(b_arr, i_arr, "oe"), column(b_arr, i_arr, "rep_frac")
    packaged_test = column(b_arr, i_arr, "split") == "test"
    Xk = rows_matrix(b_arr, i_arr, FEAT)
    need_cnn = t["kind"] in ("D1", "PAIR") and t["cls"] == "dELS"
    Ee = rows_matrix(b_arr, i_arr, ENCD) if need_cnn else None
    seed_list = SEEDS if t["kind"] in ("D1", "PAIR") else SEEDS[:1]
    S = {m: np.full(len(y), np.nan) for m in ("comp3_lr", "xgb_k6") + (("shallow_cnn",) if need_cnn else ())}
    for k in range(NF):
        te, va = fold == k, fold == (k + 1) % NF
        tr = ~te & ~va
        if min(int(y[te].sum()), int(len(y[te]) - y[te].sum())) == 0 or min(int(y[tr].sum()), int(len(y[tr]) - y[tr].sum())) < 5:
            continue
        Z = np.c_[gc, oe, rep]
        sc = StandardScaler().fit(Z[tr])
        S["comp3_lr"][te] = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(Z[tr]), y[tr]).decision_function(sc.transform(Z[te]))
        xs, cn = fit_fold(Xk, Ee, y, tr, va, seed_list, need_cnn)
        S["xgb_k6"][te] = logit(np.mean([m.predict_proba(Xk[te])[:, 1] for m in xs], axis=0))
        if need_cnn:
            S["shallow_cnn"][te] = logit(np.mean([cnn_predict_enc(m, Ee[te]) for m in cn], axis=0))
        if k == 0 and t["kind"] == "D1" and t["cls"] == "dELS":
            MODELS_KEEP[t["X"]] = {"xgb": xs, "cnn": cn}
    # saved zero-shot scores exist only on the packaged test chromosomes (the saved models were trained on the other chromosomes)
    for fam in ("xgb", "cnn"):
        v = np.full(len(y), np.nan)
        for b in BIOS:
            mk = (b_arr == b) & packaged_test
            if not mk.any():
                continue
            if t["kind"] == "PAIR":
                v[mk] = SAV[(t["A"], b)][fam][i_arr[mk]] - SAV[(t["B"], b)][fam][i_arr[mk]]
            else:
                v[mk] = SAV[(t["X"], b)][fam][i_arr[mk]]
        S[f"saved_{fam}"] = v
    trained = [m for m in S if not m.startswith("saved_")]
    for scope, pool, models in (("oof_all_chroms", np.where(~np.isnan(S["xgb_k6"]))[0], trained),
                                ("chr19_22", np.where(packaged_test & ~np.isnan(S["xgb_k6"]))[0], list(S))):
        if len(pool) == 0:
            continue
        yp = y[pool]
        sets = {"full": np.ones(len(pool), dtype=bool), "gc_cpg_matched": matched_mask([gc[pool], oe[pool]], yp, 8),
                "gc_cpg_rep_matched": matched_mask3(gc[pool], oe[pool], rep[pool], yp)}
        for sname, mk in sets.items():
            idx = pool[mk]
            if min(int(y[idx].sum()), int(len(idx) - y[idx].sum())) < 10:
                SKIP.append({"task": t["name"], "reason": f"scope {scope} set {sname} has {int(y[idx].sum())} pos / {int(len(idx)-y[idx].sum())} neg"})
                continue
            base = float(y[idx].mean())
            Sm = {m: S[m] for m in models}
            bt = boot_task(y, Sm, chrom, idx, B_BOOT, rng_b) if sname != "gc_cpg_rep_matched" and (scope == "oof_all_chroms" or t["kind"] in ("D1", "PAIR")) else None
            for m in models:
                au, ap = float(fast_auc(y[idx], S[m][idx])), fast_ap(y[idx], S[m][idx])
                row = {"task": t["name"], "kind": t["kind"], "cls": t["cls"], "bio": t.get("X", f"{t.get('A')}_vs_{t.get('B')}"), "scope": scope, "set": sname, "model": m,
                       "n": len(idx), "n_pos": int(y[idx].sum()), "n_chrom": int(len(np.unique(chrom[idx]))), "base_rate": base, "auroc": au, "auprc": ap, "auprc_minus_base": ap - base}
                if bt:
                    for kind in ("window", "chrom"):
                        for k, name in ((0, "auroc"), (1, "auprc")):
                            lo, hi = ci([r[m][k] for r in bt[kind]])
                            row[f"{name}_{kind}_lo"], row[f"{name}_{kind}_hi"] = lo, hi
                            if m != "comp3_lr":
                                lo, hi = ci([r[m][k] - r["comp3_lr"][k] for r in bt[kind]])
                                row[f"d{name}_vs_comp3_{kind}_lo"], row[f"d{name}_vs_comp3_{kind}_hi"] = lo, hi
                    row["dauroc_vs_comp3"] = au - float(fast_auc(y[idx], S["comp3_lr"][idx]))
                    row["dauprc_vs_comp3"] = ap - fast_ap(y[idx], S["comp3_lr"][idx])
                RES.append(row)
            if sname == "gc_cpg_matched" and scope == "oof_all_chroms":
                PREDS.append(pd.DataFrame({"task": t["name"], "id": column(b_arr, i_arr, "id")[idx], "chrom": chrom[idx], "y": y[idx], **{m: S[m][idx] for m in S}}))
    ok_ = ~np.isnan(S["xgb_k6"])
    print(f"[{time.time()-T0:.0f}s] {t['name']}: n {n1}/{n0} | OOF AUROC " + ", ".join(f"{m} {fast_auc(y[ok_], S[m][ok_]):.3f}" for m in trained), flush=True)
    pd.DataFrame(RES).to_csv(OUT / "specificity_metrics.csv", index=False)
    pd.DataFrame(COUNTS).to_csv(OUT / "task_counts.csv", index=False)
    pd.DataFrame(SKIP).to_csv(OUT / "skipped.csv", index=False)
    if PREDS:
        pd.concat(PREDS).to_parquet(OUT / "specificity_preds_matched_oof.parquet", index=False)

RES = pd.DataFrame(RES)
RES.to_csv(OUT / "specificity_metrics.csv", index=False)
pd.DataFrame(COUNTS).to_csv(OUT / "task_counts.csv", index=False)
pd.DataFrame(SKIP).to_csv(OUT / "skipped.csv", index=False)

# %% [markdown]
# ## Precommitted verdicts

# %%
def get(task, model, scope, sset="gc_cpg_matched"):
    r = RES[(RES.task == task) & (RES.model == model) & (RES.set == sset) & (RES.scope == scope)]
    return r.iloc[0] if len(r) else None


PRED_ALL = pd.concat(PREDS) if PREDS else pd.DataFrame(columns=["task", "id", "chrom", "y", "xgb_k6"])


def verdict_for(scope):
    v = {"scope": scope, "a_cells": [], "b_cells": {}}
    na, n_eval = 0, 0
    for X in BIOS:
        r = get(f"D1_dELS_{X}", "xgb_k6", scope)
        if r is None:
            v["a_cells"].append({"biosample": X, "status": "skipped"})
            continue
        n_eval += 1
        ok = bool(r.dauprc_vs_comp3 >= 0.03 and r.dauprc_vs_comp3_chrom_lo > 0)
        na += ok
        v["a_cells"].append({"biosample": X, "dauprc_vs_comp3": float(r.dauprc_vs_comp3), "chrom_ci": [float(r.dauprc_vs_comp3_chrom_lo), float(r.dauprc_vs_comp3_chrom_hi)],
                             "xgb_auprc": float(r.auprc), "comp3_auprc": float(get(f"D1_dELS_{X}", "comp3_lr", scope).auprc), "base_rate": float(r.base_rate),
                             "n_pos": int(r.n_pos), "n_chrom": int(r.n_chrom), "passes": ok})
    v["a_n_pass"], v["a_n_evaluable"] = int(na), n_eval
    v["a_verdict"] = ("not evaluable" if n_eval < 3 else "supported" if na >= 2 else "mixed" if na == 1 else "falsified")
    # (b): paired chromosome-bootstrap differences between pairwise tasks (shared chromosome draw across the tasks)
    names = {"K562_T": "PAIR_dELS_k562_vs_tcell", "GM_T": "PAIR_dELS_gm12878_vs_tcell", "K562_GM": "PAIR_dELS_k562_vs_gm12878"}
    pr = {k: get(n, "xgb_k6", scope) for k, n in names.items()}
    v["b_cells"] = {k: (None if r is None else float(r.auroc)) for k, r in pr.items()}
    if all(r is not None for r in pr.values()):
        pc = {}
        for k, n in names.items():
            d = PRED_ALL[PRED_ALL.task == n]
            if scope == "chr19_22":
                d = d[d.chrom.isin(test_chroms)]
            pc[k] = (d.y.values, d.xgb_k6.values, d.chrom.values)
        chs = sorted(set(np.concatenate([np.unique(x[2]) for x in pc.values()])))
        rngb = np.random.default_rng(5)
        d1, d2 = [], []
        for _ in range(100 if SMOKE else 1000):
            cc = rngb.choice(chs, len(chs))
            a = {}
            for k, (yy, ss, ch) in pc.items():
                j = np.concatenate([np.where(ch == c)[0] for c in cc])
                a[k] = fast_auc(yy[j], ss[j]) if len(j) and 0 < yy[j].sum() < len(j) else np.nan
            d1.append(a["K562_T"] - a["GM_T"])
            d2.append(a["K562_GM"] - a["GM_T"])
        c1, c2 = ci(d1), ci(d2)
        f1, f2 = v["b_cells"]["K562_T"] - v["b_cells"]["GM_T"], v["b_cells"]["K562_GM"] - v["b_cells"]["GM_T"]
        ok1, ok2 = bool(f1 > 0 and c1[0] > 0), bool(f2 > 0 and c2[0] > 0)
        v["b_diffs"] = {"K562_T_minus_GM_T": {"diff": float(f1), "chrom_ci": list(c1), "passes": ok1},
                        "K562_GM_minus_GM_T": {"diff": float(f2), "chrom_ci": list(c2), "passes": ok2}}
        v["b_verdict"] = "supported" if ok1 and ok2 else "partial" if ok1 or ok2 else "falsified"
    else:
        v["b_verdict"] = "not evaluable (a pairwise dELS task was skipped)"
    return v


verdict = {"smoke": SMOKE, "primary_scope": "oof_all_chroms", "primary": verdict_for("oof_all_chroms"), "sensitivity_chr19_22": verdict_for("chr19_22")}
(OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))
print(json.dumps(verdict, indent=1))

# %% [markdown]
# ## Lineage-motif ablation (D1, dELS, only-in-X test elements)

# %%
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
    for m in motifs:
        Pm = np.array(m.pop("rows"))
        m["P"] = (Pm + 1e-3) / (Pm + 1e-3).sum(1, keepdims=True)
    return motifs


JASPAR = read_meme(find("jaspar2024_core_vert_nr.meme"))
LINEAGE = {"k562": {"GATA1", "TAL1"}, "gm12878": {"SPI1", "EBF1", "PAX5"}, "tcell": {"TCF7", "LEF1", "RUNX1", "RUNX2", "RUNX3"}}
LM = {}
for lin, names in LINEAGE.items():
    LM[lin] = [m for m in JASPAR if set(m["name"].upper().replace(" ", "").split("::")) & names]
    print(lin, "motifs:", [(m["id"], m["name"]) for m in LM[lin]])
    assert LM[lin], f"no JASPAR motif found for {lin}"
THR = 0.85


def motif_hits(seq_enc, motifs):
    """merged (start, end) intervals of motif hits (both strands, relative score >= THR) in one encoded sequence (values 0-3, 4 = N)."""
    L = len(seq_enc)
    iv = []
    oh = np.zeros((L, 4), dtype=np.float32)
    ok = seq_enc < 4
    oh[np.where(ok)[0], seq_enc[ok]] = 1
    for m in motifs:
        W = len(m["P"])
        lo = np.log(m["P"] / 0.25)
        mx, mn = lo.max(1).sum(), lo.min(1).sum()
        for mat in (lo, lo[::-1, ::-1]):
            win = np.lib.stride_tricks.sliding_window_view(oh, (W, 4))[:, 0]
            sc = np.einsum("nwa,wa->n", win, mat)
            rel = (sc - mn) / (mx - mn)
            for s in np.where(rel >= THR)[0]:
                iv.append((int(s), int(s) + W))
    iv.sort()
    merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def shuffle_intervals(enc_row, ivs, rng):
    out = enc_row.copy()
    for s, e in ivs:
        out[s:e] = rng.permutation(out[s:e])
    return out


def random_intervals(L, ivs, rng):
    taken = np.zeros(L, dtype=bool)
    for s, e in ivs:
        taken[s:e] = True
    out = []
    for s, e in ivs:
        w = e - s
        for _ in range(50):
            p = int(rng.integers(0, L - w + 1))
            if not taken[p : p + w].any():
                taken[p : p + w] = True
                out.append((p, p + w))
                break
    return out


def score_enc(models, E):
    """mean logit-probability over models: models = {'xgb': [...], 'cnn': [...]}"""

    seqs = ["".join("ACGTN"[v] for v in row) for row in E]
    xp = logit(np.mean([m.predict_proba(kmer_features(seqs, 6))[:, 1] for m in models["xgb"]], axis=0))
    cp = logit(np.mean([cnn_predict_enc(m, E) for m in models["cnn"]], axis=0)) if models["cnn"] else None
    return xp, cp


ABL = []
rng_a = np.random.default_rng(21)
for X in BIOS:
    if X not in MODELS_KEEP:
        continue
    P = T[X]
    te = ((P.split == "test") & (P.classification == "dELS") & P.g_only).values  # fold 0 = chr19-22: the models in MODELS_KEEP never saw these
    E = ENCD[X][te]
    if len(E) > 1500:
        E = E[rng_a.choice(len(E), 1500, replace=False)]
    base_x, base_c = score_enc(MODELS_KEEP[X], E)
    for lin in BIOS:
        hits = [motif_hits(r, LM[lin]) for r in E]
        has = np.array([len(h) > 0 for h in hits])
        if has.sum() < 20:
            ABL.append({"biosample": X, "lineage": lin, "n_with_hits": int(has.sum()), "note": "too few sequences with hits"})
            continue
        Eh = E[has]
        hh = [h for h in hits if h]
        shuf = np.stack([shuffle_intervals(r, h, rng_a) for r, h in zip(Eh, hh)])
        sx, sc_ = score_enc(MODELS_KEEP[X], shuf)
        obs = {"xgb": float((base_x[has] - sx).mean()), "cnn": None if sc_ is None else float((base_c[has] - sc_).mean())}
        null = {"xgb": [], "cnn": []}
        for _ in range(R_NULL):
            rr = np.stack([shuffle_intervals(r, random_intervals(E.shape[1], h, rng_a), rng_a) for r, h in zip(Eh, hh)])
            rx, rc = score_enc(MODELS_KEEP[X], rr)
            null["xgb"].append(float((base_x[has] - rx).mean()))
            if rc is not None:
                null["cnn"].append(float((base_c[has] - rc).mean()))
        for fam in ("xgb", "cnn"):
            if obs[fam] is None:
                continue
            n_ = np.array(null[fam])
            ABL.append({"biosample": X, "lineage": lin, "own_lineage": X == lin, "model": fam, "n_seq": len(E), "n_with_hits": int(has.sum()),
                        "mean_hits_per_seq": float(np.mean([len(h) for h in hh])), "mean_masked_bp": float(np.mean([sum(e - s for s, e in h) for h in hh])),
                        "mean_logit_drop": obs[fam], "null_mean": float(n_.mean()), "null_sd": float(n_.std()), "n_null": len(n_),
                        "p_one_sided": float((1 + (n_ >= obs[fam]).sum()) / (1 + len(n_)))})
        print(f"[{time.time()-T0:.0f}s] ablation {X} / lineage {lin}: {obs}", flush=True)
        pd.DataFrame(ABL).to_csv(OUT / "lineage_ablation.csv", index=False)
pd.DataFrame(ABL).to_csv(OUT / "lineage_ablation.csv", index=False)
(OUT / "protocol.json").write_text(json.dumps({"smoke": SMOKE, "seeds": SEEDS, "saved_seeds": SAVED_SEEDS, "B_boot": B_BOOT, "R_null": R_NULL, "cnn_epochs": CNN_EPOCHS,
                                               "motif_threshold": THR, "device": DEV, "xgb_device": XDEV, "runtime_s": round(time.time() - T0),
                                               "min_total": MIN_TOTAL, "folds": NF, "test_chroms": test_chroms, "torch": torch.__version__, "xgboost": xgb.__version__}, indent=1))
print("done", round(time.time() - T0), "s")
