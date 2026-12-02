# %% [markdown]
# # 26 - Does a homology-clustered split change the picture? (experiment W3.3; companion CPU kernel 26a builds and validates the clusters)
#
# Background: the canonical split holds out whole chromosomes (train chr1-14,X,Y; val chr15-18; test chr19-22). That does not remove paralogous or
# repeat-derived sequence shared across the split (DATA_CARD known issue 4: leakage untested). Here the same windows are re-split by 8-mer similarity clusters.
#
# Design (fixed before any run)
#  * Similarity: Jaccard index of the sets of canonical (strand-collapsed) 8-mers of each 1 kb window (kernel 26a; exact, all pairs, per biosample).
#    Clusters = connected components of the graph with an edge when Jaccard >= tau. tau grid {0.03, 0.05, 0.10, 0.20}.
#    PRIMARY tau = the lowest grid value for which the largest component holds <= 10% of the windows of that biosample (a lower tau is more conservative;
#    the cap stops one repeat family from becoming a super-cluster). If no grid value qualifies, 0.20 is used and flagged.
#  * Clusters are assigned WHOLLY to one split (largest cluster first, to the split with the largest remaining deficit against the chromosome-split
#    train/val/test sizes). A check asserts that no edge with Jaccard >= tau crosses splits.
#  * The similarity measure is validated in 26a on a random 4,000-window GM12878 sample against minimap2 (via the mappy package) and, on a stratified
#    pair sample, against Biopython Smith-Waterman local alignment (BLAST is not installed on Kaggle images; the tool actually used is recorded in the output).
#    "Alignment-supported pair" = aligned block >= 100 bp and identity >= 0.70 (minimap2: mlen/blen; Smith-Waterman: matches/aligned columns).
#  * Models retrained from scratch under BOTH splits with identical code (so only the split differs): XGBoost on 6-mer frequencies (notebook-11 selected
#    configuration per biosample, learning rate 0.1 and cap 1,500 trees for the budget), ShallowCNN (notebook-07 architecture, lr 1e-3, <= 30 epochs, patience 5),
#    3 seeds each; AttnCNN (1 seed) only if the GPU budget allows (recorded). Ensemble AUROC (seed-averaged probability) on the full test set.
#  * Gap = AUROC(chromosome-split test) - AUROC(cluster-split test), 95% bootstrap over clusters (500 replicates; the two test sets are resampled independently).
#
# AMENDMENT (after the 26a smoke run, before any full run or any model result): random 1 kb windows already have canonical-8-mer Jaccard of ~0.02-0.03 (compositional
#  background), so the original tau grid {0.03,0.05,0.10,0.20} is replaced by {0.10,0.15,0.20,0.30,0.50}; ONE common tau for the three biosamples = the lowest grid value with
#  (i) largest component <= 10% of windows in every biosample and (ii) precision against alignment >= 0.5 (else 0.50, flagged). Alignment tools: BLAST+ blastn (primary,
#  apt-get inside Kaggle), minimap2 via mappy (secondary; it drops highly repetitive minimizers and so under-reports repeat-family homology) and Biopython Smith-Waterman on a
#  stratified pair sample. "Supported" = local alignment >= 100 bp at >= 70% identity. H2 and H1/H0 below are unchanged.
# BUDGET AMENDMENT (after timing the 26 smoke run on the full tables, before the full run; the tables hold 85k-129k windows, not the ~50k assumed): XGBoost cap 1,000 trees
#  (patience 50) and CNNs at most 20 epochs (patience 5) instead of 1,500 and 30; AttnCNN 1 seed, ShallowCNN and XGBoost 3 seeds, as designed. Same settings in both splits.
#
# PRECOMMITTED READING (written before any run)
#  H1 (the chromosome split was materially optimistic): for BOTH XGBoost-6mer and ShallowCNN the gap is > 0.01 with the 95% interval lower bound > 0 in at least 2 of 3 biosamples.
#  H0 (not materially optimistic): for BOTH models the interval UPPER bound is <= 0.01 in at least 2 of 3 biosamples.
#  Mixed otherwise (reported with the sizes). A negative gap (cluster split easier) is reported literally.
#  H2 (similarity measure usable as a homology proxy; decided in 26a): at primary tau, >= 50% of sampled Jaccard-defined pairs are alignment-supported (precision)
#     AND >= 50% of minimap2-defined homologous pairs have Jaccard >= tau (recall). If not, the clusters are reported as "not validated against alignment" and the
#     verdict on H1/H0 is stated as conditional on that.
#  Also reported (no rule): (a) leakage dose-response: AUROC of the chromosome-split models on test windows binned by max Jaccard to any train window;
#  (b) calibration per GC decile (mean predicted probability minus positive rate, ECE) in both splits; (c) CNN-minus-XGBoost gap under both splits (is the
#  notebook-13 GM12878 CNN edge preserved?); (d) composition of each test set (cluster-size distribution, GC, repeat fraction).
#  Caveats stated in advance: a cluster-split test set is enriched for unique, singleton sequences, so the gap mixes leakage with composition (control (a) separates part of
#  this); different test windows in the two splits, so the gap is unpaired; 3 seeds; single tau-rule; Jaccard of 8-mers is a heuristic and low-complexity or short
#  repeat sequence can link windows without homology; windows within a cluster are correlated (cluster bootstrap addresses sampling noise only).
# No pretrained language models.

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
ATTN_SEEDS = [0] if (SMOKE or os.environ.get("IRG_ATTN", "1") == "1") else []
B_BOOT = 20 if SMOKE else 500
XCAP, XES = (30, 5) if SMOKE else (1000, 50)
MAX_EPOCHS, PATIENCE, BS, LR = (1, 1, 256, 1e-3) if SMOKE else (20, 5, 256, 1e-3)
BIOS = ["tcell", "k562", "gm12878"]
SCHEMES = ["chromosome", "cluster"]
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
print("26a protocol:", {k: P26A[k] for k in ("primary", "alignment_tools", "H2_at_primary_tau_gm12878", "smoke")})
PROTO = [json.load(open(p)) for p in glob.glob("/kaggle/input/**/protocol.json", recursive=True)]
SEL = next(({b: j["selected"][b]["params"] for b in BIOS} for j in PROTO if "selected" in j), None)
assert SEL, "notebook-11 protocol.json not found"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, "smoke", SMOKE, "xgboost", xgb.__version__, "torch", torch.__version__)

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
# ## Train under both splits, evaluate, cluster-bootstrap

# %%
FAMS = ["xgb_k6", "shallow_cnn"] + (["attn_cnn"] if ATTN_SEEDS else [])
RAW, AUC_ROWS, GAP_ROWS, DOSE, CALIB, COMP, TIMES = [], [], [], [], [], [], []
PREDS = {}
for b in BIOS:
    d = pd.read_csv(CL / f"clusters_{b}.csv.gz")
    base = pd.read_parquet(DATA / f"{b}_gc_matched.parquet")
    d = d.merge(base[["id", "sequence", "gc"]], on="id", how="left", validate="1:1")
    d = d.merge(REP[REP.biosample == b][["id", "rep_frac"]], on="id", how="left", validate="1:1")
    assert d.sequence.notna().all()
    # smoke mode keeps the full tables (1 epoch / 30 trees / 1 seed) so that it measures the real per-epoch cost
    tau = float(d.primary_tau.iloc[0])
    ccol = f"cluster_tau{tau:g}" if f"cluster_tau{tau:g}" in d.columns else f"cluster_tau{tau}"
    seqs = d.sequence.tolist()
    y_all = d.label.values.astype(int)
    X6 = kmer_features(seqs)
    Xcnn = torch.from_numpy(np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs]))
    gc = d.gc.values.astype(np.float64)
    oe = cpg_oe(seqs)
    csize = d.groupby(ccol)[ccol].transform("size").values
    cfg = {**SEL[b], "learning_rate": 0.1}
    TE = {}
    for scheme in SCHEMES:
        sv = d["chr_split" if scheme == "chromosome" else "cluster_split"].values
        tr, va, te = sv == "train", sv == "val", sv == "test"
        yt = y_all[te]
        mk = matched_mask([gc[te], oe[te]], yt, 8)
        print(f"[{time.time()-T0:.0f}s] {b} {scheme}: train {tr.sum()} val {va.sum()} test {te.sum()} (pos rate train {y_all[tr].mean():.3f} test {yt.mean():.3f}), matched {mk.sum()}", flush=True)
        P = {f: [] for f in FAMS}
        for s in SEEDS:
            t1 = time.time()
            clf = xgb.XGBClassifier(n_estimators=XCAP, tree_method="hist", device="cuda" if DEV == "cuda" else "cpu", n_jobs=-1, random_state=s, max_bin=64,
                                    early_stopping_rounds=XES, eval_metric="auc", **cfg)
            clf.fit(X6[tr], y_all[tr], eval_set=[(X6[va], y_all[va])], verbose=False)
            p = clf.predict_proba(X6[te])[:, 1]
            P["xgb_k6"].append(p)
            clf.save_model(str(MODELS_DIR / f"{b}_{scheme}_xgb_k6_s{s}.ubj"))
            RAW.append({"biosample": b, "scheme": scheme, "family": "xgb_k6", "seed": s, "auroc_val": float(clf.best_score), "auroc_test": float(fast_auc(yt, p)), "epochs_or_trees": int(clf.best_iteration),
                        "hit_cap": int(clf.best_iteration) >= XCAP - 5, "seconds": round(time.time() - t1)})
            TIMES.append(("xgb", time.time() - t1))
            del clf
            for name, seeds in (("shallow_cnn", SEEDS), ("attn_cnn", ATTN_SEEDS)):
                if s not in seeds:
                    continue
                t1 = time.time()
                model, bv, nep = train_cnn(name, Xcnn[tr], y_all[tr].astype(np.float32), Xcnn[va], y_all[va], s)
                p = cnn_predict(model, Xcnn[te])
                P[name].append(p)
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODELS_DIR / f"{b}_{scheme}_{name}_s{s}.pt")
                RAW.append({"biosample": b, "scheme": scheme, "family": name, "seed": s, "auroc_val": bv, "auroc_test": float(fast_auc(yt, p)), "epochs_or_trees": nep, "hit_cap": nep >= MAX_EPOCHS,
                            "seconds": round(time.time() - t1)})
                TIMES.append((name, time.time() - t1))
                del model
                torch.cuda.empty_cache()
            print(f"[{time.time()-T0:.0f}s] {b} {scheme} seed {s}: " + ", ".join(f"{r['family']} {r['auroc_test']:.3f}" for r in RAW[-3:]), flush=True)
            pd.DataFrame(RAW).to_csv(OUT / "raw_models.csv", index=False)
        ens = {f: np.mean(P[f], axis=0) for f in FAMS}
        TE[scheme] = dict(te=te, yt=yt, mk=mk, ens=ens, groups=cluster_groups(d[ccol].values[te]))
        for f in FAMS:
            PREDS[(b, scheme, f)] = ens[f].astype(np.float32)
            for sname, sel in (("full", np.ones(len(yt), dtype=bool)), ("gc_cpg_matched", mk)):
                AUC_ROWS.append({"biosample": b, "scheme": scheme, "family": f, "set": sname, "n": int(sel.sum()), "auroc_ensemble": float(fast_auc(yt[sel], ens[f][sel])),
                                 "auroc_seed_mean": float(np.mean([fast_auc(yt[sel], p[sel]) for p in P[f]]))})
        # composition of the test set
        sub = d[te]
        COMP.append({"biosample": b, "scheme": scheme, "n_test": int(te.sum()), "gc_mean": float(sub.gc.mean()), "rep_frac_mean": float(sub.rep_frac.mean()),
                     "median_cluster_size": float(np.median(csize[te])), "frac_in_nonsingleton_cluster": float((csize[te] > 1).mean()), "frac_in_cluster_ge_50": float((csize[te] >= 50).mean()),
                     "n_clusters_in_test": len(TE[scheme]["groups"]), "pos_rate": float(yt.mean()),
                     "frac_maxJ_to_train_ge_tau": float((sub["maxJ_to_train_chr" if scheme == "chromosome" else "maxJ_to_train_cluster"] >= tau).mean())})
        # calibration per GC decile of the test set
        gte = gc[te]
        dec = np.digitize(gte, np.quantile(gte, np.linspace(0, 1, 11)[1:-1]))
        for f in FAMS:
            p = ens[f]
            for sname, sset in (("full", np.ones(len(yt), dtype=bool)), ("gc_cpg_matched", mk)):
                CALIB.append({"biosample": b, "scheme": scheme, "family": f, "set": sname, "gc_decile": "all", "n": int(sset.sum()), "mean_pred": float(p[sset].mean()),
                              "pos_rate": float(yt[sset].mean()), "ece": ece(yt[sset], p[sset]), "brier": float(np.mean((p[sset] - yt[sset]) ** 2))})
                for q in range(10):
                    s_ = (dec == q) & sset
                    if s_.sum() < 20:
                        continue
                    CALIB.append({"biosample": b, "scheme": scheme, "family": f, "set": sname, "gc_decile": q + 1, "gc_lo": float(gte[s_].min()), "gc_hi": float(gte[s_].max()), "n": int(s_.sum()),
                                  "mean_pred": float(p[s_].mean()), "pos_rate": float(yt[s_].mean()), "ece": ece(yt[s_], p[s_]), "brier": float(np.mean((p[s_] - yt[s_]) ** 2))})
        # dose-response (chromosome split): AUROC by max Jaccard to any train window
        if scheme == "chromosome":
            mj = d["maxJ_to_train_chr"].values[te]
            edges = [(0.0, 0.03), (0.03, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 2.0)]
            for lo, hi in edges:
                s_ = (mj >= lo) & (mj < hi)
                for f in FAMS:
                    DOSE.append({"biosample": b, "family": f, "maxJ_bin": f"[{lo},{min(hi,1)})", "n": int(s_.sum()), "n_pos": int(yt[s_].sum()),
                                 "auroc": float(fast_auc(yt[s_], ens[f][s_])) if s_.sum() > 0 else np.nan})
    # cluster-bootstrap gaps
    rng = np.random.default_rng(7)
    boots = {f: [] for f in FAMS}
    within = {s: [] for s in SCHEMES}
    for _ in range(B_BOOT):
        ia, ic = boot_idx(TE["chromosome"]["groups"], rng), boot_idx(TE["cluster"]["groups"], rng)
        for f in FAMS:
            boots[f].append(fast_auc(TE["chromosome"]["yt"][ia], TE["chromosome"]["ens"][f][ia]) - fast_auc(TE["cluster"]["yt"][ic], TE["cluster"]["ens"][f][ic]))
        for s, ii in (("chromosome", ia), ("cluster", ic)):
            T = TE[s]
            within[s].append([fast_auc(T["yt"][ii], T["ens"]["shallow_cnn"][ii]) - fast_auc(T["yt"][ii], T["ens"]["xgb_k6"][ii])] +
                             ([fast_auc(T["yt"][ii], T["ens"]["attn_cnn"][ii]) - fast_auc(T["yt"][ii], T["ens"]["xgb_k6"][ii])] if "attn_cnn" in FAMS else []))
    for f in FAMS:
        pt = fast_auc(TE["chromosome"]["yt"], TE["chromosome"]["ens"][f]) - fast_auc(TE["cluster"]["yt"], TE["cluster"]["ens"][f])
        lo, hi = np.percentile(boots[f], [2.5, 97.5])
        GAP_ROWS.append({"biosample": b, "kind": "chromosome_minus_cluster", "family": f, "gap": float(pt), "ci_lo": float(lo), "ci_hi": float(hi), "primary_tau": tau})
    for s in SCHEMES:
        arr = np.array(within[s])
        for k, f in enumerate(["shallow_cnn", "attn_cnn"][: arr.shape[1]]):
            pt = fast_auc(TE[s]["yt"], TE[s]["ens"][f]) - fast_auc(TE[s]["yt"], TE[s]["ens"]["xgb_k6"])
            lo, hi = np.percentile(arr[:, k], [2.5, 97.5])
            GAP_ROWS.append({"biosample": b, "kind": f"{f}_minus_xgb_k6_within_{s}", "family": f, "gap": float(pt), "ci_lo": float(lo), "ci_hi": float(hi), "primary_tau": tau})
    for nm, rows in (("auroc", AUC_ROWS), ("gaps", GAP_ROWS), ("dose_response", DOSE), ("calibration_gc_decile", CALIB), ("test_composition", COMP)):
        pd.DataFrame(rows).to_csv(OUT / f"{nm}.csv", index=False)
    for scheme in SCHEMES:
        pd.DataFrame({"id": d.id.values[TE[scheme]["te"]], "y": TE[scheme]["yt"], **{f: PREDS[(b, scheme, f)] for f in FAMS}}).to_parquet(OUT / f"preds_{b}_{scheme}.parquet", index=False)
    print(f"[{time.time()-T0:.0f}s] {b} gaps:", pd.DataFrame(GAP_ROWS).query("biosample == @b and kind == 'chromosome_minus_cluster'")[["family", "gap", "ci_lo", "ci_hi"]].round(4).to_dict("records"), flush=True)
    del X6, Xcnn

# %% [markdown]
# ## Precommitted rule

# %%
G = pd.DataFrame(GAP_ROWS)
G1 = G[(G.kind == "chromosome_minus_cluster") & G.family.isin(["xgb_k6", "shallow_cnn"])]
h1 = {f: int(((g.gap > 0.01) & (g.ci_lo > 0)).sum()) for f, g in G1.groupby("family")}
h0 = {f: int((g.ci_hi <= 0.01).sum()) for f, g in G1.groupby("family")}
verdict = "H1" if all(v >= 2 for v in h1.values()) else ("H0" if all(v >= 2 for v in h0.values()) else "mixed")
print("biosamples satisfying H1 (gap > 0.01 and CI lower > 0):", h1)
print("biosamples satisfying H0 (CI upper <= 0.01):", h0)
print("VERDICT:", verdict, "| H2 (26a, GM12878 primary tau):", P26A.get("H2_at_primary_tau_gm12878"))
pd.set_option("display.width", 220, "display.max_columns", 30)
print(pd.DataFrame(AUC_ROWS).query("set == 'full'").round(4).to_string(index=False))
print(G.round(4).to_string(index=False))
json.dump({"verdict": verdict, "h1_counts": h1, "h0_counts": h0, "H2": P26A.get("H2_at_primary_tau_gm12878"), "primary": P26A["primary"], "alignment_tools": P26A["alignment_tools"],
           "xgb_config": {b: {**SEL[b], "learning_rate": 0.1} for b in BIOS}, "xgb_cap": XCAP, "xgb_es": XES, "cnn": {"lr": LR, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "bs": BS},
           "seeds": SEEDS, "attn_seeds": ATTN_SEEDS, "bootstrap": B_BOOT, "smoke": SMOKE, "mean_seconds_per_model": {k: float(np.mean([t for n, t in TIMES if n == k])) for k in set(n for n, _ in TIMES)},
           "torch": torch.__version__, "xgboost": xgb.__version__, "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
