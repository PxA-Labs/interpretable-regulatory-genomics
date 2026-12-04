# %% [markdown]
# # 31 - Label-stratified cluster control for W3.3 (does the chromosome-to-cluster AUROC drop survive when the positive rate is held fixed?)
#
# Gap being closed. In notebook 26 (docs/results/clustered_resplit.md) the cluster-split test sets have a positive rate of 0.23-0.28, the chromosome-split test sets 0.50
# (train/val/test are all 0.50 in the chromosome split; in the 26 cluster split train was 0.59, val 0.29, test 0.23-0.28, because clusters are label-correlated: singletons are
# 0.23-0.27 positive, larger clusters mostly positive). The AUROC drop chromosome minus cluster (0.037-0.070) therefore mixes homology leakage with a different test population
# and a different train/test prior, and cannot be attributed to leakage. Here the SAME clusters (tau = 0.2, kernel 26a assignments) are re-assigned to train/val/test with a
# label-stratified algorithm so that each split has the same size and the same positive rate as the corresponding chromosome split, and the same model families are retrained.
#
# Design (fixed before any run)
#  * Clusters: the connected components at Jaccard >= 0.2 of canonical 8-mer sets (column cluster_tau0.2 of clusters_<biosample>.csv.gz, kernel 26a). Whole clusters go to one split.
#  * Stratified assignment (deterministic, seed 0), per biosample. Targets: for each split s in {train, val, test}, size N_s and positive count P_s equal to those of the chromosome
#    split (so the positive rate is 0.500 in every split). Each cluster c has size n_c and positives p_c. Step 1, greedy: clusters in descending n_c (stable), each placed in the split
#    that minimises J = sum_s [((size_s - N_s)/N)^2 + ((pos_s - P_s)/N)^2] after placement. Step 2, local search: 200,000 random proposals (move one cluster to another split, or swap two
#    clusters between splits), accepted only if J decreases; stops early if J = 0. Tolerance (precommitted): final |positive rate - 0.500| <= 0.005 and |size - N_s| <= 2% of N_s in every
#    split of every biosample; if not met the run is flagged and reported as such. Checks asserted in code: no cluster id appears in two splits (hence no edge >= tau crosses splits),
#    every window assigned once.
#  * Models retrained from scratch on the stratified split with exactly the notebook-26 code and settings: XGBoost 6-mer (notebook-11 configuration per biosample, learning rate 0.1,
#    cap 1,000 trees, patience 50), ShallowCNN (seeds 0,1,2), AttnCNN (seed 0), at most 20 epochs, patience 5 (budget amendment of notebook 26 retained so the three splits are comparable).
#    The chromosome-split and unstratified-cluster results are NOT retrained: their per-window ensemble predictions are read from the kernel-26 output (same models, same windows).
#  * Metric: ensemble AUROC (seed-averaged probability) on the full test set (primary, as in 26) and on the GC/CpG-matched subset of each test set (same matching function as 26, 8x8
#    quantile bins of GC and CpG o/e, balanced within bin).
#  * Comparison per family and biosample: (a) chromosome split, (b) stratified-cluster split, (c) the earlier unstratified cluster split. Gaps with 95% percentile intervals from a
#    cluster bootstrap (500 replicates). DEVIATION FROM "PAIRED": the three test sets contain different windows, so a window-level pairing does not exist; the three test sets are resampled
#    independently, by cluster (tau = 0.2 components), which covers test-sampling noise only (not training-seed variance; 3 seeds, AttnCNN 1 seed).
#
# PRECOMMITTED READING (written before any run)
#  Primary quantity: G_ab = AUROC(chromosome test) - AUROC(stratified-cluster test), full test sets.
#  H1 (leakage/homology effect supported): for BOTH XGBoost-6mer and ShallowCNN, G_ab >= 0.02 with the 95% interval lower bound > 0 in at least 2 of the 3 biosamples.
#  H0 (the earlier drop is explained by the different population): otherwise.
#  AttnCNN (1 seed) is reported but is not part of the rule. The matched-set gaps are reported with the same rule applied (no verdict weight beyond the full-set rule).
#  What each outcome would and would NOT show (stated in advance):
#   - H1 would show that holding sizes and positive rate fixed does not remove the drop, so label prior mismatch alone does not explain it; it would NOT show that homology is the
#     cause: the stratified test set still differs from the chromosome test set in cluster composition (the chromosome split puts near-duplicate windows on both sides by design,
#     the cluster split removes them, and the cluster test set also differs in genomic location, repeat content and GC). A residual drop is consistent with leakage but also with
#     any other population difference, and with training-set composition differences.
#   - H0 would show that the earlier 0.037-0.070 gap is not reproduced once positive rate (and thus the label/cluster-size mix) is matched, so the earlier gap should not be quoted as a
#     leakage estimate; it would NOT show that the chromosome split is leakage-free (there may be small leakage the test cannot resolve at 0.02, and 0.02 is a materiality threshold
#     chosen by us, not a statistical one).
#   - AUROC is, in expectation, invariant to the positive rate for fixed class-conditional score distributions. Matching the rate therefore matters here mostly because clusters are label
#     correlated: the unstratified split changed WHICH windows are positives and negatives in test (e.g. test negatives mostly singletons), not just their proportion. The stratified split
#     restores a label/cluster-size mix, which is what this control checks; it does not make the two test sets identical populations.
#  Also reported (no rule): per-split composition (size, positive rate, GC, repeat fraction, cluster-size mix, largest-cluster share); AUROC on windows in singleton versus non-singleton
#  clusters in each test set; CNN-minus-XGBoost gaps in the stratified split; the stratified-versus-unstratified difference G_bc.
#  Known risk stated in advance: the exact-match assignment may put one very large cluster (up to 2,500-5,500 windows, 10-20% of the test set in the worst case) in the test set. The
#  cluster bootstrap reflects this as wide intervals; the share is reported. No rule change is made for it.
# No pretrained language models. Budget: 2 GPU-hours hard ceiling for the track (smoke + full); expected about 0.6 GPU-hours.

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
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2]
ATTN_SEEDS = [0]
B_BOOT = 20 if SMOKE else 500
LS_ITERS = 20000 if SMOKE else 200000
XCAP, XES = (30, 5) if SMOKE else (1000, 50)
MAX_EPOCHS, PATIENCE, BS, LR = (1, 1, 256, 1e-3) if SMOKE else (20, 5, 256, 1e-3)
BIOS = ["tcell", "k562", "gm12878"]
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("/kaggle/working/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
m = glob.glob("/kaggle/input/**/tcell_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
rf = glob.glob("/kaggle/input/**/repeat_fractions.parquet", recursive=True)
assert rf, "attach dataset irg-repeat-coverage"
REP = pd.read_parquet(rf[0])
cp = glob.glob("/kaggle/input/**/clusters_tcell.csv.gz", recursive=True)
assert cp, "attach kernel irg-26a-cluster-validate"
CL = Path(cp[0]).parent
P26A = json.load(open(CL / "protocol.json"))
TAU = P26A["primary"]["tau"]
assert TAU == 0.2, TAU
PROTO = [json.load(open(p)) for p in glob.glob("/kaggle/input/**/protocol.json", recursive=True)]
SEL = next(({b: j["selected"][b]["params"] for b in BIOS} for j in PROTO if "selected" in j), None)
assert SEL, "notebook-11 protocol.json not found"


def pred26(b, scheme):
    g = glob.glob(f"/kaggle/input/**/preds_{b}_{scheme}.parquet", recursive=True)
    assert g, f"attach kernel irg-26-clustered-resplit (preds_{b}_{scheme}.parquet)"
    return pd.read_parquet(g[0])


DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, "smoke", SMOKE, "xgboost", xgb.__version__, "torch", torch.__version__)

# %% [markdown]
# ## Features, matching, models (identical to notebook 26)

# %% [markdown]
# ## Features, matching, models (same definitions as notebooks 07 / 11 / 15)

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
def cnn_predict(model, X):
    model.eval()
    ps = []
    for i in range(0, len(X), 1024):
        xb = X[i : i + 1024].to(DEV).long()
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            p = (torch.sigmoid(model(onehot_batch(xb))) + torch.sigmoid(model(onehot_batch(revcomp(xb))))) / 2
        ps.append(p.float().cpu())
    return torch.cat(ps).numpy()


def train_cnn(name, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNNS[name]().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    ytr_t = torch.from_numpy(ytr).float()
    best, best_state, bad = -1.0, None, 0
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), BS):
            b = perm[i : i + BS]
            xb = Xtr[b].to(DEV).long()
            flip = torch.rand(len(b), device=DEV) < 0.5
            xb = torch.where(flip[:, None], revcomp(xb), xb)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(onehot_batch(xb)), ytr_t[b].to(DEV))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        auc = roc_auc_score(yva, cnn_predict(model, Xva))
        sched.step(auc)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, float(best), ep + 1


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum((b == k).sum() * abs(p[b == k].mean() - y[b == k].mean()) for k in range(nb) if (b == k).any()) / len(y))


def cluster_groups(cl):
    order = np.argsort(cl, kind="stable")
    cnt = np.bincount(np.unique(cl, return_inverse=True)[1])
    return np.split(order, np.cumsum(cnt)[:-1])


def boot_idx(groups, rng):
    g = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[i] for i in g])



# %% [markdown]
# ## Label-stratified cluster assignment

# %%
SPL = ["train", "val", "test"]


def stratified_assign(cl, y, target_n, target_p, seed=0, iters=200000):
    """Assign whole clusters to splits so that each split matches target size and positive count. Returns (split name per window, final cost J)."""
    u, inv = np.unique(cl, return_inverse=True)
    n = np.bincount(inv).astype(float)
    p = np.bincount(inv, weights=y).astype(float)
    N = float(sum(target_n.values()))
    tn = np.array([target_n[s] for s in SPL], float)
    tp = np.array([target_p[s] for s in SPL], float)

    def cost(cn, cp):
        return float((((cn - tn) / N) ** 2).sum() + (((cp - tp) / N) ** 2).sum())

    a = np.zeros(len(u), int)
    cn, cp = np.zeros(3), np.zeros(3)
    for c in np.argsort(-n, kind="stable"):
        best = min(range(3), key=lambda s: cost(cn + (np.arange(3) == s) * n[c], cp + (np.arange(3) == s) * p[c]))
        a[c] = best
        cn[best] += n[c]
        cp[best] += p[c]
    rng = np.random.default_rng(seed)
    cur = cost(cn, cp)
    for _ in range(iters):
        if cur < 1e-12:
            break
        if rng.random() < 0.5:
            c, t = rng.integers(len(u)), rng.integers(3)
            s = a[c]
            if t == s:
                continue
            nn, pp = cn.copy(), cp.copy()
            nn[s] -= n[c]; pp[s] -= p[c]; nn[t] += n[c]; pp[t] += p[c]
            k = cost(nn, pp)
            if k < cur:
                a[c], cn, cp, cur = t, nn, pp, k
        else:
            c, e = rng.integers(len(u), size=2)
            s, t = a[c], a[e]
            if s == t:
                continue
            nn, pp = cn.copy(), cp.copy()
            nn[s] += n[e] - n[c]; pp[s] += p[e] - p[c]; nn[t] += n[c] - n[e]; pp[t] += p[c] - p[e]
            k = cost(nn, pp)
            if k < cur:
                a[c], a[e], cn, cp, cur = t, s, nn, pp, k
    return np.array(SPL)[a[inv]], cur


# %% [markdown]
# ## Train on the stratified split, evaluate against the stored chromosome and unstratified-cluster predictions, cluster bootstrap

# %%
FAMS = ["xgb_k6", "shallow_cnn", "attn_cnn"]
SCHEMES = ["chromosome", "stratified", "cluster"]  # cluster = the earlier unstratified assignment (notebook 26)
RAW, AUC_ROWS, GAP_ROWS, COMP, STRAT_ROWS, ASSIGN_CHECK, SIZE_ROWS, TIMES = [], [], [], [], [], [], [], []
for b in BIOS:
    d = pd.read_csv(CL / f"clusters_{b}.csv.gz")
    base = pd.read_parquet(DATA / f"{b}_gc_matched.parquet")
    d = d.merge(base[["id", "sequence", "gc"]], on="id", how="left", validate="1:1")
    d = d.merge(REP[REP.biosample == b][["id", "rep_frac"]], on="id", how="left", validate="1:1")
    assert d.sequence.notna().all()
    ccol = "cluster_tau0.2"
    y_all = d.label.values.astype(int)
    tn = d.chr_split.value_counts().to_dict()
    tp = d[d.label == 1].chr_split.value_counts().to_dict()
    sv_new, J = stratified_assign(d[ccol].values, y_all, tn, tp, iters=LS_ITERS)
    d["strat_split"] = sv_new
    # checks: no cluster crosses splits; all windows assigned; tolerance
    assert d.groupby(ccol).strat_split.nunique().max() == 1, "a cluster crosses splits"
    assert set(np.unique(sv_new)) == set(SPL)
    tol_ok = True
    for s_ in SPL:
        sel_ = sv_new == s_
        r, nsz = float(y_all[sel_].mean()), int(sel_.sum())
        ok = abs(r - 0.5) <= 0.005 and abs(nsz - tn[s_]) <= 0.02 * tn[s_]
        tol_ok &= ok
        SIZE_ROWS.append({"biosample": b, "split": s_, "n": nsz, "n_target_chromosome": int(tn[s_]), "pos_rate": r, "pos_rate_chromosome": float(y_all[d.chr_split.values == s_].mean()),
                          "pos_rate_unstratified_cluster": float(y_all[d.cluster_split.values == s_].mean()), "n_unstratified_cluster": int((d.cluster_split.values == s_).sum()),
                          "tolerance_met": bool(ok), "cost_J": J})
    print(f"[{time.time()-T0:.0f}s] {b}: stratified assignment J={J:.3g}, tolerance met: {tol_ok}", flush=True)
    d[["id", "chrom", "label", ccol, "chr_split", "cluster_split", "strat_split"]].to_csv(OUT / f"strat_assignment_{b}.csv.gz", index=False)

    seqs = d.sequence.tolist()
    X6 = kmer_features(seqs)
    Xcnn = torch.from_numpy(np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs]))
    gc = d.gc.values.astype(np.float64)
    oe = cpg_oe(seqs)
    csize = d.groupby(ccol)[ccol].transform("size").values
    cfg = {**SEL[b], "learning_rate": 0.1}
    col = {"chromosome": "chr_split", "stratified": "strat_split", "cluster": "cluster_split"}
    TE = {}
    # stored predictions for chromosome and unstratified-cluster (from kernel 26)
    for scheme in ("chromosome", "cluster"):
        te = d[col[scheme]].values == "test"
        pr = pred26(b, scheme)
        assert (pr.id.values == d.id.values[te]).all(), f"id order mismatch {b} {scheme}"
        TE[scheme] = dict(te=te, yt=y_all[te], ens={f: pr[f].values.astype(np.float64) for f in FAMS})
    # train stratified
    tr, va, te = sv_new == "train", sv_new == "val", sv_new == "test"
    yt = y_all[te]
    print(f"[{time.time()-T0:.0f}s] {b} stratified: train {tr.sum()} val {va.sum()} test {te.sum()} (pos rate train {y_all[tr].mean():.3f} val {y_all[va].mean():.3f} test {yt.mean():.3f})", flush=True)
    P = {f: [] for f in FAMS}
    for s in SEEDS:
        t1 = time.time()
        clf = xgb.XGBClassifier(n_estimators=XCAP, tree_method="hist", device="cuda" if DEV == "cuda" else "cpu", n_jobs=-1, random_state=s, max_bin=64,
                                early_stopping_rounds=XES, eval_metric="auc", **cfg)
        clf.fit(X6[tr], y_all[tr], eval_set=[(X6[va], y_all[va])], verbose=False)
        p = clf.predict_proba(X6[te])[:, 1]
        P["xgb_k6"].append(p)
        clf.save_model(str(MODELS_DIR / f"{b}_stratified_xgb_k6_s{s}.ubj"))
        RAW.append({"biosample": b, "scheme": "stratified", "family": "xgb_k6", "seed": s, "auroc_val": float(clf.best_score), "auroc_test": float(fast_auc(yt, p)),
                    "epochs_or_trees": int(clf.best_iteration), "hit_cap": int(clf.best_iteration) >= XCAP - 5, "seconds": round(time.time() - t1)})
        TIMES.append(("xgb", time.time() - t1))
        del clf
        for name, seeds in (("shallow_cnn", SEEDS), ("attn_cnn", ATTN_SEEDS)):
            if s not in seeds:
                continue
            t1 = time.time()
            model, bv, nep = train_cnn(name, Xcnn[tr], y_all[tr].astype(np.float32), Xcnn[va], y_all[va], s)
            p = cnn_predict(model, Xcnn[te])
            P[name].append(p)
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODELS_DIR / f"{b}_stratified_{name}_s{s}.pt")
            RAW.append({"biosample": b, "scheme": "stratified", "family": name, "seed": s, "auroc_val": bv, "auroc_test": float(fast_auc(yt, p)), "epochs_or_trees": nep,
                        "hit_cap": nep >= MAX_EPOCHS, "seconds": round(time.time() - t1)})
            TIMES.append((name, time.time() - t1))
            del model
            torch.cuda.empty_cache()
        print(f"[{time.time()-T0:.0f}s] {b} stratified seed {s}: " + ", ".join(f"{r['family']} {r['auroc_test']:.3f}" for r in RAW[-3:]), flush=True)
        pd.DataFrame(RAW).to_csv(OUT / "raw_models.csv", index=False)
    TE["stratified"] = dict(te=te, yt=yt, ens={f: np.mean(P[f], axis=0).astype(np.float64) for f in FAMS})
    pd.DataFrame({"id": d.id.values[te], "y": yt, **{f: TE["stratified"]["ens"][f].astype(np.float32) for f in FAMS}}).to_parquet(OUT / f"preds_{b}_stratified.parquet", index=False)

    # per-scheme masks, groups, AUROC tables, composition
    for scheme in SCHEMES:
        T = TE[scheme]
        sub = d[T["te"]]
        T["mk"] = matched_mask([gc[T["te"]], oe[T["te"]]], T["yt"], 8)
        T["cs"] = csize[T["te"]]
        T["gfull"] = cluster_groups(sub[ccol].values)
        mk_idx = np.where(T["mk"])[0]
        gm = cluster_groups(sub[ccol].values[mk_idx])
        T["gmatch"] = [mk_idx[g] for g in gm]
        for f in FAMS:
            for sname, sel in (("full", np.ones(len(T["yt"]), dtype=bool)), ("gc_cpg_matched", T["mk"]), ("singleton_clusters", T["cs"] == 1), ("nonsingleton_clusters", T["cs"] > 1)):
                AUC_ROWS.append({"biosample": b, "scheme": scheme, "family": f, "set": sname, "n": int(sel.sum()), "n_pos": int(T["yt"][sel].sum()),
                                 "auroc_ensemble": float(fast_auc(T["yt"][sel], T["ens"][f][sel]))})
        csz = d.groupby(ccol).size()
        big = csz.sort_values(ascending=False)
        top = float(csz[sub[ccol].unique()].max()) / len(sub)
        COMP.append({"biosample": b, "scheme": scheme, "n_test": int(len(sub)), "pos_rate": float(T["yt"].mean()), "gc_mean": float(sub.gc.mean()), "rep_frac_mean": float(sub.rep_frac.mean()),
                     "median_cluster_size": float(np.median(T["cs"])), "frac_in_nonsingleton_cluster": float((T["cs"] > 1).mean()), "frac_in_cluster_ge_50": float((T["cs"] >= 50).mean()),
                     "n_clusters_in_test": len(T["gfull"]), "largest_cluster_share_of_test": top, "n_matched": int(T["mk"].sum()),
                     "frac_maxJ_to_train_ge_tau": float((sub["maxJ_to_train_chr"] >= TAU).mean()) if scheme == "chromosome" else (0.0 if scheme == "cluster" else np.nan)})
    COMP[-2]["note"] = "stratified: maxJ to train not computed (clusters disjoint by construction)"

    # cluster bootstrap: three test sets resampled independently
    rng = np.random.default_rng(7)
    boots = {(sn, f, g): [] for sn in ("full", "gc_cpg_matched") for f in FAMS for g in ("ab", "ac", "bc")}
    within = []
    for _ in range(B_BOOT):
        idx = {sc: {"full": boot_idx(TE[sc]["gfull"], rng), "gc_cpg_matched": boot_idx(TE[sc]["gmatch"], rng)} for sc in SCHEMES}
        for sn in ("full", "gc_cpg_matched"):
            for f in FAMS:
                A = {sc: fast_auc(TE[sc]["yt"][idx[sc][sn]], TE[sc]["ens"][f][idx[sc][sn]]) for sc in SCHEMES}
                boots[(sn, f, "ab")].append(A["chromosome"] - A["stratified"])
                boots[(sn, f, "ac")].append(A["chromosome"] - A["cluster"])
                boots[(sn, f, "bc")].append(A["stratified"] - A["cluster"])
        ii, T = idx["stratified"]["full"], TE["stratified"]
        within.append([fast_auc(T["yt"][ii], T["ens"][f][ii]) - fast_auc(T["yt"][ii], T["ens"]["xgb_k6"][ii]) for f in ("shallow_cnn", "attn_cnn")])
    pt = lambda sn, f, a, c: fast_auc(TE[a]["yt"][TE[a]["mk"] if sn != "full" else slice(None)], TE[a]["ens"][f][TE[a]["mk"] if sn != "full" else slice(None)]) - \
        fast_auc(TE[c]["yt"][TE[c]["mk"] if sn != "full" else slice(None)], TE[c]["ens"][f][TE[c]["mk"] if sn != "full" else slice(None)])
    for (sn, f, g), arr in boots.items():
        a, c = {"ab": ("chromosome", "stratified"), "ac": ("chromosome", "cluster"), "bc": ("stratified", "cluster")}[g]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        GAP_ROWS.append({"biosample": b, "set": sn, "family": f, "kind": {"ab": "chromosome_minus_stratified", "ac": "chromosome_minus_unstratified_cluster", "bc": "stratified_minus_unstratified_cluster"}[g],
                         "gap": float(pt(sn, f, a, c)), "ci_lo": float(lo), "ci_hi": float(hi)})
    w = np.array(within)
    for k, f in enumerate(["shallow_cnn", "attn_cnn"]):
        T = TE["stratified"]
        lo, hi = np.percentile(w[:, k], [2.5, 97.5])
        GAP_ROWS.append({"biosample": b, "set": "full", "family": f, "kind": f"{f}_minus_xgb_k6_within_stratified", "gap": float(fast_auc(T["yt"], T["ens"][f]) - fast_auc(T["yt"], T["ens"]["xgb_k6"])),
                         "ci_lo": float(lo), "ci_hi": float(hi)})
    for nm, rows in (("auroc", AUC_ROWS), ("gaps", GAP_ROWS), ("test_composition", COMP), ("stratified_split_sizes", SIZE_ROWS)):
        pd.DataFrame(rows).to_csv(OUT / f"{nm}.csv", index=False)
    print(f"[{time.time()-T0:.0f}s] {b} gaps (full):", pd.DataFrame(GAP_ROWS).query("biosample == @b and set == 'full' and kind == 'chromosome_minus_stratified'")[["family", "gap", "ci_lo", "ci_hi"]].round(4).to_dict("records"), flush=True)
    del X6, Xcnn

# %% [markdown]
# ## Precommitted rule

# %%
G = pd.DataFrame(GAP_ROWS)


def rule(sname):
    G1 = G[(G.kind == "chromosome_minus_stratified") & (G.set == sname) & G.family.isin(["xgb_k6", "shallow_cnn"])]
    return {f: int(((g.gap >= 0.02) & (g.ci_lo > 0)).sum()) for f, g in G1.groupby("family")}


h1_full, h1_matched = rule("full"), rule("gc_cpg_matched")
verdict = "H1" if all(v >= 2 for v in h1_full.values()) and len(h1_full) == 2 else "H0"
tol = pd.DataFrame(SIZE_ROWS).tolerance_met.all()
print("biosamples satisfying H1 (gap >= 0.02 and CI lower > 0), full sets:", h1_full, "| matched sets:", h1_matched)
print("VERDICT (full-set rule):", verdict, "| stratification tolerance met in all splits:", bool(tol))
pd.set_option("display.width", 220, "display.max_columns", 30)
print(pd.DataFrame(SIZE_ROWS).round(4).to_string(index=False))
print(pd.DataFrame(AUC_ROWS).query("set in ['full', 'gc_cpg_matched']").round(4).to_string(index=False))
print(G.round(4).to_string(index=False))
print(pd.DataFrame(COMP).round(4).to_string(index=False))
json.dump({"verdict": verdict, "h1_counts_full": h1_full, "h1_counts_matched": h1_matched, "tolerance_met": bool(tol), "tau": TAU, "ls_iters": LS_ITERS,
           "xgb_config": {b: {**SEL[b], "learning_rate": 0.1} for b in BIOS}, "xgb_cap": XCAP, "xgb_es": XES, "cnn": {"lr": LR, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "bs": BS},
           "seeds": SEEDS, "attn_seeds": ATTN_SEEDS, "bootstrap": B_BOOT, "smoke": SMOKE, "mean_seconds_per_model": {k: float(np.mean([t for n, t in TIMES if n == k])) for k in set(n for n, _ in TIMES)},
           "torch": torch.__version__, "xgboost": xgb.__version__, "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
