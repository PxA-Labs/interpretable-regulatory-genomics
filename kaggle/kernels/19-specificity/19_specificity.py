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
B_BOOT = 10 if SMOKE else 300
R_NULL = 3 if SMOKE else 40
CNN_EPOCHS = 2 if SMOKE else 20
POS_CAP = 3000 if SMOKE else None  # smoke: subsample positives per table
BIOS = ["tcell", "k562", "gm12878"]
CLASSES = ["dELS", "PLS", "pELS"]
MIN_TEST, MIN_TRAIN = 30, 50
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
    wv = np.where(yva == 1, len(yva) / (2 * max(yva.sum(), 1)), len(yva) / (2 * max(len(yva) - yva.sum(), 1)))
    clf = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5, tree_method="hist", device=XDEV,
                            n_jobs=-1, random_state=seed, early_stopping_rounds=40, eval_metric="logloss")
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
        ap = fast_ap(yva, cnn_predict_enc(m, Eva))
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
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


def overlap_any(q, ref):
    """bool per row of q: window overlaps at least 1 bp of some ref window (all frames have chrom,start,end)."""
    flag = np.zeros(len(q), dtype=bool)
    for c, g in q.groupby("chrom"):
        r = ref[ref.chrom == c].sort_values("start")
        if r.empty:
            continue
        ps, pe = r.start.values, r.end.values
        cm = np.maximum.accumulate(pe)
        hi = np.searchsorted(ps, g.end.values, side="left")  # reference windows starting before the query end
        ok = hi > 0
        v = np.zeros(len(g), dtype=bool)
        v[ok] = cm[hi[ok] - 1] > g.start.values[ok]
        flag[q.index.get_indexer(g.index)] = v
    return flag


FULLPOS = {b: pd.read_parquet(DATA / f"{b}_gc_matched.parquet", columns=["chrom", "start", "end", "label_binary"]).query("label_binary==1") for b in BIOS}
MEMBER = []
for X in BIOS:
    P = T[X]
    others = [o for o in BIOS if o != X]
    inn, absent = {}, {}
    for o in others:
        inn[o] = P.accession.isin(POSACC[o]).values
        touch = overlap_any(P, FULLPOS[o])
        absent[o] = ~inn[o] & ~touch  # clean absence
    amb = np.zeros(len(P), dtype=bool)
    for o in others:
        amb |= ~inn[o] & ~absent[o]
    all3 = np.all([inn[o] for o in others], axis=0)
    only = np.all([absent[o] for o in others], axis=0)
    any_in = np.any([inn[o] for o in others], axis=0)
    P["g_all3"] = all3
    P["g_only"] = only
    P["g_d2pos"] = np.any([absent[o] for o in others], axis=0) & ~amb & ~all3
    P["g_d3neg"] = any_in & ~amb
    P["g_amb"] = amb
    P["oe"] = cpg_oe(P.sequence.tolist())
    MEMBER.append({"biosample": X, "n_pos": len(P), "all3": int(all3.sum()), "only": int(only.sum()), "ambiguous_adjacent_excluded": int(amb.sum()),
                   **{f"{c}_{g}": int((P.classification == c).values[P[g]].sum()) for c in CLASSES for g in ("g_all3", "g_only")}})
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
    pos = {"D1": P.g_only, "D2": P.g_d2pos, "D3": P.g_only}[kind].values & c
    neg = {"D1": P.g_all3, "D2": P.g_all3, "D3": P.g_d3neg}[kind].values & c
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
        for kind in ("D1", "D2", "D3"):
            TASKS.append({"kind": kind, "cls": cls, "X": X, "name": f"{kind}_{cls}_{X}"})
    for A, B in (("k562", "tcell"), ("gm12878", "tcell"), ("k562", "gm12878")):
        TASKS.append({"kind": "PAIR", "cls": cls, "A": A, "B": B, "name": f"PAIR_{cls}_{A}_vs_{B}"})

MODELS_KEEP = {}  # (X) -> models for D1 dELS (used by the ablation)
RES, SKIP, PREDS, COUNTS = [], [], [], []
SETS = ["full", "gc_cpg_matched", "gc_cpg_rep_matched"]
rng_b = np.random.default_rng(11)


def ci(v):
    v = np.asarray([x for x in v if not np.isnan(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 20 else (np.nan, np.nan)


def boot_task(y, S, chrom, idx, B, rng):
    """Window (stratified by y) and chromosome-cluster bootstrap. Returns {kind: {model: [(auroc, auprc)...]}}."""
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


for t in TASKS:
    parts = task_parts(t["kind"], t["cls"], t.get("X"), t.get("A"), t.get("B"))
    b_arr, i_arr, y = assemble(parts)
    split = column(b_arr, i_arr, "split")
    chrom = column(b_arr, i_arr, "chrom")
    cnt = {s: (int(((split == s) & (y == 1)).sum()), int(((split == s) & (y == 0)).sum())) for s in ("train", "val", "test")}
    COUNTS.append({"task": t["name"], **{f"{s}_{n}": cnt[s][k] for s in cnt for k, n in enumerate(("pos", "neg"))}})
    why = None
    if min(cnt["train"]) < MIN_TRAIN or min(cnt["val"]) < 5:
        why = f"train/val counts {cnt['train']} {cnt['val']}"
    elif min(cnt["test"]) < MIN_TEST:
        why = f"test counts {cnt['test']}"
    if why:
        SKIP.append({"task": t["name"], "reason": why})
        print("skip", t["name"], why)
        continue
    gc, oe, rep = column(b_arr, i_arr, "gc"), column(b_arr, i_arr, "oe"), column(b_arr, i_arr, "rep_frac")
    Xk = rows_matrix(b_arr, i_arr, FEAT)
    tr, va, te = split == "train", split == "val", split == "test"
    Z = np.c_[gc, oe, rep]
    sc = StandardScaler().fit(Z[tr])
    S = {}
    seeds_p = []
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(Z[tr]), y[tr])
    S["comp3_lr"] = np.full(len(y), np.nan)
    S["comp3_lr"][te] = lr.decision_function(sc.transform(Z[te]))
    xs = [train_xgb(Xk[tr], y[tr], Xk[va], y[va], s) for s in SEEDS]
    S["xgb_k6"] = np.full(len(y), np.nan)
    S["xgb_k6"][te] = logit(np.mean([m.predict_proba(Xk[te])[:, 1] for m in xs], axis=0))
    cnns = []
    if t["kind"] in ("D1", "PAIR"):
        Ee = rows_matrix(b_arr, i_arr, ENCD)
        cnns = [train_cnn(Ee[tr], y[tr], Ee[va], y[va], s, CNN_EPOCHS) for s in SEEDS]
        S["shallow_cnn"] = np.full(len(y), np.nan)
        S["shallow_cnn"][te] = logit(np.mean([cnn_predict_enc(m, Ee[te]) for m in cnns], axis=0))
    # saved zero-shot scores: positive class = A (PAIR) or X (D*)
    for fam in ("xgb", "cnn"):
        v = np.full(len(y), np.nan)
        for b in BIOS:
            mk = (b_arr == b) & te
            if not mk.any():
                continue
            if t["kind"] == "PAIR":
                v[mk] = SAV[(t["A"], b)][fam][i_arr[mk]] - SAV[(t["B"], b)][fam][i_arr[mk]]
            else:
                v[mk] = SAV[(t["X"], b)][fam][i_arr[mk]]
        S[f"saved_{fam}"] = v
    if t["kind"] == "D1" and t["cls"] == "dELS":
        MODELS_KEEP[t["X"]] = {"xgb": xs, "cnn": cnns}
    ti = np.where(te)[0]
    yt = y[ti]
    sets = {"full": np.ones(len(ti), dtype=bool), "gc_cpg_matched": matched_mask([gc[ti], oe[ti]], yt, 8),
            "gc_cpg_rep_matched": matched_mask3(gc[ti], oe[ti], rep[ti], yt)}
    for sname, mk in sets.items():
        idx = ti[mk]
        if min(int(y[idx].sum()), int(len(idx) - y[idx].sum())) < 10:
            SKIP.append({"task": t["name"], "reason": f"set {sname} has {int(y[idx].sum())} pos / {int(len(idx)-y[idx].sum())} neg"})
            continue
        base = float(y[idx].mean())
        bt = boot_task(y, S, chrom, idx, B_BOOT, rng_b) if sname != "gc_cpg_rep_matched" else None
        for m in S:
            au, ap = float(fast_auc(y[idx], S[m][idx])), fast_ap(y[idx], S[m][idx])
            row = {"task": t["name"], "kind": t["kind"], "cls": t["cls"], "bio": t.get("X", f"{t.get('A')}_vs_{t.get('B')}"), "set": sname, "model": m, "n": len(idx),
                   "n_pos": int(y[idx].sum()), "n_chrom": int(len(np.unique(chrom[idx]))), "base_rate": base, "auroc": au, "auprc": ap, "auprc_minus_base": ap - base}
            if bt:
                for kind in ("window", "chrom"):
                    for k, name in ((0, "auroc"), (1, "auprc")):
                        lo, hi = ci([r[m][k] for r in bt[kind]])
                        row[f"{name}_{kind}_lo"], row[f"{name}_{kind}_hi"] = lo, hi
                    if m != "comp3_lr":
                        for k, name in ((0, "auroc"), (1, "auprc")):
                            lo, hi = ci([r[m][k] - r["comp3_lr"][k] for r in bt[kind]])
                            row[f"d{name}_vs_comp3_{kind}_lo"], row[f"d{name}_vs_comp3_{kind}_hi"] = lo, hi
                    row["dauroc_vs_comp3"] = au - float(fast_auc(y[idx], S["comp3_lr"][idx]))
                    row["dauprc_vs_comp3"] = ap - fast_ap(y[idx], S["comp3_lr"][idx])
            RES.append(row)
        if sname == "gc_cpg_matched":
            PREDS.append(pd.DataFrame({"task": t["name"], "id": column(b_arr, i_arr, "id")[idx], "y": y[idx], **{m: S[m][idx] for m in S}}))
    print(f"[{time.time()-T0:.0f}s] {t['name']}: test {cnt['test']} | " + ", ".join(f"{m} {fast_auc(yt, S[m][ti]):.3f}" for m in S), flush=True)
    pd.DataFrame(RES).to_csv(OUT / "specificity_metrics.csv", index=False)
    pd.DataFrame(COUNTS).to_csv(OUT / "task_counts.csv", index=False)
    pd.DataFrame(SKIP).to_csv(OUT / "skipped.csv", index=False)
    pd.concat(PREDS).to_parquet(OUT / "specificity_preds_matched.parquet", index=False)
RES = pd.DataFrame(RES)
RES.to_csv(OUT / "specificity_metrics.csv", index=False)
pd.DataFrame(COUNTS).to_csv(OUT / "task_counts.csv", index=False)
pd.DataFrame(SKIP).to_csv(OUT / "skipped.csv", index=False)

# %% [markdown]
# ## Precommitted verdicts

# %%
def get(task, model, sset="gc_cpg_matched"):
    r = RES[(RES.task == task) & (RES.model == model) & (RES.set == sset)]
    return r.iloc[0] if len(r) else None


verdict = {"smoke": SMOKE, "a_cells": [], "b_cells": []}
na = 0
for X in BIOS:
    r = get(f"D1_dELS_{X}", "xgb_k6")
    if r is None:
        verdict["a_cells"].append({"biosample": X, "status": "skipped"})
        continue
    ok = bool(r.dauprc_vs_comp3 >= 0.03 and r.dauprc_vs_comp3_chrom_lo > 0)
    na += ok
    verdict["a_cells"].append({"biosample": X, "dauprc_vs_comp3": float(r.dauprc_vs_comp3), "chrom_ci": [float(r.dauprc_vs_comp3_chrom_lo), float(r.dauprc_vs_comp3_chrom_hi)],
                               "xgb_auprc": float(r.auprc), "comp3_auprc": float(get(f"D1_dELS_{X}", "comp3_lr").auprc), "base_rate": float(r.base_rate), "passes": ok})
verdict["a_n_pass"] = int(na)
verdict["a_verdict"] = "supported" if na >= 2 else "mixed" if na == 1 else "falsified"
# (b): paired chromosome-bootstrap differences between pairwise tasks (shared chromosome draw across the tasks)
pair_names = {"K562_T": "PAIR_dELS_k562_vs_tcell", "GM_T": "PAIR_dELS_gm12878_vs_tcell", "K562_GM": "PAIR_dELS_k562_vs_gm12878"}
pr = {k: get(v, "xgb_k6") for k, v in pair_names.items()}
verdict["b_cells"] = {k: (None if r is None else float(r.auroc)) for k, r in pr.items()}
nb = 0
if all(r is not None for r in pr.values()):
    P = {k: PREDS_df for k, PREDS_df in ((k, pd.concat(PREDS)[lambda d: d.task == v]) for k, v in pair_names.items())}
    chrom_of = {}
    for b in BIOS:
        chrom_of.update(dict(zip(T[b].id, T[b].chrom)))
    rngb = np.random.default_rng(5)
    B2 = 100 if SMOKE else 1000
    pc = {k: (P[k].y.values, P[k].xgb_k6.values, np.array([chrom_of[i] for i in P[k].id])) for k in P}
    chs = sorted(set(np.concatenate([np.unique(v[2]) for v in pc.values()])))
    d1, d2 = [], []
    for _ in range(B2):
        cc = rngb.choice(chs, len(chs))
        a = {}
        for k, (yy, ss, ch) in pc.items():
            j = np.concatenate([np.where(ch == c)[0] for c in cc])
            a[k] = fast_auc(yy[j], ss[j]) if 0 < yy[j].sum() < len(j) else np.nan
        d1.append(a["K562_T"] - a["GM_T"])
        d2.append(a["K562_GM"] - a["GM_T"])
    c1, c2 = ci(d1), ci(d2)
    diff1, diff2 = verdict["b_cells"]["K562_T"] - verdict["b_cells"]["GM_T"], verdict["b_cells"]["K562_GM"] - verdict["b_cells"]["GM_T"]
    ok1, ok2 = bool(diff1 > 0 and c1[0] > 0), bool(diff2 > 0 and c2[0] > 0)
    nb = int(ok1) + int(ok2)
    verdict["b_diffs"] = {"K562_T_minus_GM_T": {"diff": float(diff1), "chrom_ci": list(c1), "passes": ok1}, "K562_GM_minus_GM_T": {"diff": float(diff2), "chrom_ci": list(c2), "passes": ok2}}
    verdict["b_verdict"] = "supported" if nb == 2 else "partial" if nb == 1 else "falsified"
else:
    verdict["b_verdict"] = "not evaluable (a pairwise dELS task was skipped)"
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
    te = ((P.split == "test") & (P.classification == "dELS") & P.g_only).values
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
                                               "min_test": MIN_TEST, "min_train": MIN_TRAIN, "torch": torch.__version__, "xgboost": xgb.__version__}, indent=1))
print("done", round(time.time() - T0), "s")
