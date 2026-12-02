# %% [markdown]
# # 22 - Planted grammar on real backgrounds: where does motif-pair grammar beat composition? (experiment W2.3)
#
# Question: when the only label-relevant signal is a *grammar rule* (two motifs at a fixed spacing / orientation), which model families can learn it,
# and at which spacings does a CNN beat XGBoost on k-mer features? Synthetic signal on real DNA: backgrounds are GM12878 GC-matched negative windows
# (notebook 02 tables, same chromosome split), so background composition, GC and repeats are realistic. Implemented in-house (inMOTIFin-style;
# the inMOTIFin package was not verified and is not used). The two motifs are fixed synthetic 8-mers, not real transcription-factor motifs.
#
# DESIGN (fixed before any run)
#  * Window: 500 bp centre crop of the background. Backgrounds containing either motif (or its reverse complement) are dropped.
#  * Positive = motif A then motif B, same strand, gap g bases apart (A end to B start), pair placed at a uniformly random position.
#  * Negative arms, each built on the SAME background as its positive (paired; fresh random position):
#      spacing     : same A and B, same strand, gap drawn uniformly from [0,120] with |gap-g| >= 2 (same motif content; only spacing differs),
#      orientation : same A, B replaced by its reverse complement at gap g (grammar = orientation; k-mer content of the insert differs, caveat),
#      order       : same A and B, same strand, same gap g, order swapped (B then A): identical insert content, so only order/arrangement differs.
#                    ADDED AFTER THE SMOKE RUN (v1) and before the full run: smoke showed the orientation arm is trivially solved by k-mer presence
#                    (XGBoost 1.000 because reverse-complement B has different k-mers), so it cannot test grammar; the order arm can. No rule depends on it.
#      presence    : motifs absent (control: all models must reach ~1, otherwise the models/pipeline are broken).
#  * Grid: spacing arm g in {0,2,4,6,8,12,16,24,32,64,100} x n_train pairs in {500, 3000}; orientation and order arms g in {0,6,12,32,100} (n=3000);
#    presence arm (n=3000). Val 1000 pairs, test 2000 pairs per cell, backgrounds from the matching split (train/val/test chromosomes).
#  * Models (fixed hyper-parameters, no search; unequal tuning is a stated limitation): ShallowCNN (nb07 architecture; one conv layer, global max pool),
#    AttnCNN (nb07), DilatedCNN (new: 7 residual dilated conv blocks, dilations 1..64), XGBoost on 6-mer frequencies ("xgb_k6"),
#    XGBoost on the three notebook-15 spaced masks ("xgb_spaced"; masks span at most 9 bp), XGBoost on 1-3-mer composition only ("xgb_comp").
#    No reverse-complement averaging (it would blur orientation grammar). Early stopping on validation AUROC. Selected by validation, never test.
#  * Metric: test AUROC; ensemble over seeds; 95% pair-resampling bootstrap (windows, not seeds).
#
# PRECOMMITTED READING (written before any run)
#  Cells "beyond 6 bp" = spacing arm, g in {8,12,16,24,32,64,100}, n_train=3000 (7 cells). Per cell: best CNN (max over the three CNN families by VALIDATION AUROC)
#  minus best XGBoost (max over xgb_k6 / xgb_spaced by VALIDATION AUROC), test AUROC gap with bootstrap CI.
#  H1 (grammar beats k-mers, the CNN wins): gap >= 0.05 with CI lower bound > 0 in at least 6 of the 7 cells.
#  H0 (k-mers suffice): gap < 0.05 in at least 6 of the 7 cells; the claim then is only that k-mers (up to the features used here) suffice at those spacings.
#  Otherwise "mixed": report the map; no summary claim.
#  Validity gates (must hold or the cell/benchmark is not interpretable): (a) xgb_comp test AUROC within 0.5 +- 0.03 in every spacing cell
#  (identical composition by construction; the guard against leakage through background or motif composition); (b) presence-arm AUROC >= 0.95 for the
#  best CNN and the best XGBoost. If (a) fails, no gap from that cell is interpreted.
#  Also reported (no rule): the full map (best-CNN minus best-XGB and every model's AUROC per cell), CNN-vs-n_train effect, orientation arm, which CNN families fail.
#  Interpretation limits stated in advance: synthetic motifs and a single motif pair; XGBoost spaced masks cannot span gaps above ~1 bp by construction, so
#  "k-mers suffice" is a statement about these features only, not about k-mer models with long-range pair features; 2 seeds; fixed (untuned) hyper-parameters;
#  one background source (GM12878 negatives); positive-vs-negative AUROC measures learnability of the rule, not any property of real regulatory DNA.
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

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE", "0") == "1"  # smoke run v1 pushed with the default flipped to "1"
SEEDS = [0] if SMOKE else [0, 1]
B_BOOT = 30 if SMOKE else 300
L = 500
N_VAL, N_TEST = (150, 300) if SMOKE else (1000, 2000)
NTR_BIG, NTR_SMALL = (400, 150) if SMOKE else (3000, 500)
MAX_EP = 3 if SMOKE else 40
XGB_TREES = 40 if SMOKE else 800
TIME_LIMIT_S = float(os.environ.get("IRG_TIME_LIMIT_S", 7200))  # hard stop for the cell loop (never silent: skipped cells are listed)
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("/kaggle/working/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
m = glob.glob("/kaggle/input/**/gm12878_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
XDEV = "cuda" if DEV == "cuda" else "cpu"
print("device", DEV, "smoke", SMOKE, "xgboost", xgb.__version__, "torch", torch.__version__)

MOTIF_A, MOTIF_B = "ACTAGTCA", "GGTATCCT"  # synthetic; no CpG, not self-reverse-complementary
rc_str = lambda s: s.translate(str.maketrans("ACGT", "TGCA"))[::-1]
assert "CG" not in MOTIF_A + MOTIF_B and MOTIF_A != rc_str(MOTIF_A) and MOTIF_B != rc_str(MOTIF_B) and MOTIF_A != rc_str(MOTIF_B)
enc = lambda s: np.array(["ACGT".index(c) for c in s], dtype=np.uint8)
A_, B_ = enc(MOTIF_A), enc(MOTIF_B)
Brc_ = enc(rc_str(MOTIF_B))

# %% [markdown]
# ## Backgrounds: GM12878 GC-matched negatives, per split, 500 bp centre crop, motif-free

# %%
d = pd.read_parquet(m[0])
print("table", d.shape, "seq length median", d.sequence.str.len().median(), "min", d.sequence.str.len().min())
d = d[d.label_binary == 0]
BAD = (MOTIF_A, rc_str(MOTIF_A), MOTIF_B, rc_str(MOTIF_B))
rng_bg = np.random.default_rng(2024)
need = {"train": NTR_BIG, "val": N_VAL, "test": N_TEST}
BG = {}
for sp_, nn_ in need.items():
    ss = d[d.split == sp_].sequence.values
    ss = ss[rng_bg.permutation(len(ss))]
    keep = []
    for s in ss:
        if len(s) < L:
            continue
        o = (len(s) - L) // 2
        c = s[o : o + L].upper()
        if set(c) <= set("ACGT") and not any(b in c for b in BAD):
            keep.append(c)
        if len(keep) == nn_:
            break
    assert len(keep) == nn_, f"only {len(keep)} usable backgrounds in split {sp_}, need {nn_}"
    BG[sp_] = np.stack([enc(c) for c in keep])
    print(sp_, "backgrounds", BG[sp_].shape, "mean GC", round(float(np.isin(BG[sp_], (1, 2)).mean()), 4))

# %% [markdown]
# ## Planting (with tests), features, models

# %%
def plant(bg, arm, g, rng):
    """bg (N,L) int array -> (X (2N,L), y): positives A+gap g+B; negatives per arm. Paired on the same background."""
    N = len(bg)
    pos, neg = bg.copy(), bg.copy()
    for i in range(N):
        span = 16 + g
        p = int(rng.integers(0, L - span + 1))
        pos[i, p : p + 8] = A_
        pos[i, p + 8 + g : p + 16 + g] = B_
        if arm == "presence":
            continue
        if arm == "spacing":
            while True:
                g2 = int(rng.integers(0, 121))
                if abs(g2 - g) >= 2:
                    break
            Bn = B_
        elif arm == "order":  # same motifs, same strand, same gap, order swapped: B then A (identical k-mer content of the insert)
            g2, Bn = g, B_
        else:
            g2, Bn = g, Brc_
        p2 = int(rng.integers(0, L - (16 + g2) + 1))
        first, second = (B_, A_) if arm == "order" else (A_, Bn)
        neg[i, p2 : p2 + 8] = first
        neg[i, p2 + 8 + g2 : p2 + 16 + g2] = second
    return np.concatenate([pos, neg]).astype(np.uint8), np.r_[np.ones(N), np.zeros(N)].astype(int)


def count_motif(X, motif):
    k = len(motif)
    hit = np.ones((X.shape[0], X.shape[1] - k + 1), dtype=bool)
    for j in range(k):
        hit &= X[:, j : j + X.shape[1] - k + 1] == motif[j]
    return hit.sum(1)


_r = np.random.default_rng(0)
_bg = BG["val"][:40]
_X, _y = plant(_bg, "spacing", 12, _r)
assert (count_motif(_X, A_) == 1).all() and (count_motif(_X, B_) == 1).all(), "spacing arm: every window must hold exactly one A and one B"
_gaps = []
for r in _X[:40]:
    a = np.where((np.lib.stride_tricks.sliding_window_view(r, 8) == A_).all(1))[0][0]
    b = np.where((np.lib.stride_tricks.sliding_window_view(r, 8) == B_).all(1))[0][0]
    _gaps.append(b - a - 8)
assert set(_gaps) == {12}, _gaps
_Xo, _ = plant(_bg, "orientation", 12, _r)
assert (count_motif(_Xo[40:], Brc_) == 1).all() and (count_motif(_Xo[40:], B_) == 0).all()
_Xd, _ = plant(_bg, "order", 12, _r)
assert (count_motif(_Xd, A_) == 1).all() and (count_motif(_Xd, B_) == 1).all()
_Xp, _ = plant(_bg, "presence", 12, _r)
assert (count_motif(_Xp[40:], A_) == 0).all()
print("planting tests passed")


def kmer_freq(X, k):
    n = X.shape[1] - k + 1
    idx = np.zeros((X.shape[0], n), dtype=np.int64)
    for j in range(k):
        idx = idx * 4 + X[:, j : j + n]
    off = idx + (np.arange(X.shape[0]) * 4**k)[:, None]
    c = np.bincount(off.ravel(), minlength=X.shape[0] * 4**k).reshape(X.shape[0], 4**k).astype(np.float32)
    return c / n


def spaced_freq(X, masks):
    outs = []
    for offs in masks:
        span = offs[-1] + 1
        n = X.shape[1] - span + 1
        idx = np.zeros((X.shape[0], n), dtype=np.int64)
        for o in offs:
            idx = idx * 4 + X[:, o : o + n]
        w = len(offs)
        off = idx + (np.arange(X.shape[0]) * 4**w)[:, None]
        outs.append(np.bincount(off.ravel(), minlength=X.shape[0] * 4**w).reshape(X.shape[0], 4**w).astype(np.float32) / n)
    return np.concatenate(outs, axis=1)


SPACED = [[0, 1, 3, 4, 6, 7], [0, 1, 4, 6, 7, 8], [0, 2, 3, 5, 6, 8]]  # notebook-15 masks
FEATS = {
    "xgb_k6": lambda X: kmer_freq(X, 6),
    "xgb_spaced": lambda X: spaced_freq(X, SPACED),
    "xgb_comp": lambda X: np.concatenate([kmer_freq(X, k) for k in (1, 2, 3)], axis=1),
}
# paired windows share a background, so composition differs only where the insert overwrites different bases: report the largest paired difference
_c = FEATS["xgb_comp"](_X)
print("paired 1-3-mer composition max |diff| (spacing arm, g=12):", float(np.abs(_c[:40] - _c[40:]).max()))


def onehot(idx):
    return F.one_hot(idx.long(), 4).float().permute(0, 2, 1)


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


class DilatedCNN(nn.Module):
    """Stem conv (k=9) then 7 residual blocks with dilations 1,2,4,...,64 (receptive field about 260 bp); global max + mean pooling."""

    def __init__(self, ch=64):
        super().__init__()
        self.stem = nn.Conv1d(4, ch, 9, padding=4)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.ReLU(), nn.Conv1d(ch, ch, 1)) for d in (1, 2, 4, 8, 16, 32, 64)])
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(ch * 2, 1)

    def forward(self, x):
        h = F.relu(self.stem(x))
        for b in self.blocks:
            h = h + b(h)
        return self.fc(self.drop(torch.cat([h.amax(-1), h.mean(-1)], -1))).squeeze(-1)


CNNS = {"shallow_cnn": ShallowCNN, "attn_cnn": AttnCNN, "dilated_cnn": DilatedCNN}
XGBS = ["xgb_k6", "xgb_spaced", "xgb_comp"]


def fast_auc(y, p):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


@torch.no_grad()
def predict(model, X):
    model.eval()
    ps = []
    for i in range(0, len(X), 512):
        xb = torch.from_numpy(X[i : i + 512]).to(DEV)
        ps.append(torch.sigmoid(model(onehot(xb))).float().cpu())
    return torch.cat(ps).numpy()


def train_cnn(cls, seed, Xtr, ytr, Xva, yva, max_ep):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = cls().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr).to(DEV)
    yt = torch.from_numpy(ytr).float().to(DEV)
    best, best_state, bad, ep_run = -1.0, None, 0, 0
    for ep in range(max_ep):
        model.train()
        perm = torch.randperm(len(Xt), device=DEV)
        for i in range(0, len(Xt), 128):
            j = perm[i : i + 128]
            loss = F.binary_cross_entropy_with_logits(model(onehot(Xt[j])), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = fast_auc(yva, predict(model, Xva))
        ep_run = ep + 1
        if a > best + 1e-4:
            best, bad = a, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(best_state)
    return model, best, ep_run


def fit_xgb(seed, Ftr, ytr, Fva, yva):
    clf = xgb.XGBClassifier(n_estimators=XGB_TREES, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5, tree_method="hist", device=XDEV,
                            max_bin=64, n_jobs=-1, random_state=seed, early_stopping_rounds=50, eval_metric="auc")
    return clf.fit(Ftr, ytr, eval_set=[(Fva, yva)], verbose=False)

# %% [markdown]
# ## Grid of cells, ordered by priority (primary rule cells first); a time guard lists skipped cells instead of overrunning

# %%
SP_G = [0, 2, 4, 6, 8, 12, 16, 24, 32, 64, 100]
OR_G = [0, 6, 12, 32, 100]
CELLS = [("spacing", g, NTR_BIG) for g in SP_G] + [("presence", 0, NTR_BIG)] + [("orientation", g, NTR_BIG) for g in OR_G] + [("order", g, NTR_BIG) for g in OR_G] + [("spacing", g, NTR_SMALL) for g in SP_G]
if SMOKE:
    CELLS = [("spacing", 12, NTR_BIG), ("presence", 0, NTR_BIG), ("orientation", 12, NTR_BIG)]
ROWS, MAP, SKIPPED, TIMES = [], [], [], []
for ci, (arm, g, ntr) in enumerate(CELLS):
    if time.time() - T0 > TIME_LIMIT_S:
        SKIPPED.append({"arm": arm, "g": g, "n_train_pairs": ntr, "reason": "time guard"})
        continue
    t1 = time.time()
    rng = np.random.default_rng(1000 + ci)
    Xtr, ytr = plant(BG["train"][:ntr], arm, g, rng)
    Xva, yva = plant(BG["val"], arm, g, rng)
    Xte, yte = plant(BG["test"], arm, g, rng)
    P_va, P_te = {}, {}
    tag = f"{arm}_g{g}_n{ntr}"
    for fam, cls in CNNS.items():
        for s in SEEDS:
            t2 = time.time()
            mod, bva, eps = train_cnn(cls, s, Xtr, ytr, Xva, yva, MAX_EP * (2 if ntr == NTR_SMALL else 1))
            P_va[(fam, s)], P_te[(fam, s)] = predict(mod, Xva), predict(mod, Xte)
            if ntr == NTR_BIG:
                torch.save(mod.state_dict(), MODELS_DIR / f"{tag}_{fam}_s{s}.pt")
            ROWS.append({"arm": arm, "g": g, "n_train_pairs": ntr, "family": fam, "seed": s, "auroc_val": float(bva), "auroc_test": float(fast_auc(yte, P_te[(fam, s)])), "epochs": eps, "seconds": round(time.time() - t2, 1)})
            del mod
    for fam in XGBS:
        Ftr, Fva, Fte = FEATS[fam](Xtr), FEATS[fam](Xva), FEATS[fam](Xte)
        for s in SEEDS:
            t2 = time.time()
            clf = fit_xgb(s, Ftr, ytr, Fva, yva)
            P_va[(fam, s)], P_te[(fam, s)] = clf.predict_proba(Fva)[:, 1], clf.predict_proba(Fte)[:, 1]
            if ntr == NTR_BIG:
                clf.save_model(str(MODELS_DIR / f"{tag}_{fam}_s{s}.ubj"))
            ROWS.append({"arm": arm, "g": g, "n_train_pairs": ntr, "family": fam, "seed": s, "auroc_val": float(fast_auc(yva, P_va[(fam, s)])), "auroc_test": float(fast_auc(yte, P_te[(fam, s)])),
                         "epochs": int(clf.best_iteration), "seconds": round(time.time() - t2, 1)})
        del Ftr, Fva, Fte
    ens_va = {f: np.mean([P_va[(f, s)] for s in SEEDS], axis=0) for f in list(CNNS) + XGBS}
    ens_te = {f: np.mean([P_te[(f, s)] for s in SEEDS], axis=0) for f in list(CNNS) + XGBS}
    av = {f: fast_auc(yva, ens_va[f]) for f in ens_va}
    at = {f: fast_auc(yte, ens_te[f]) for f in ens_te}
    bc = max(CNNS, key=lambda f: av[f])
    bx = max(["xgb_k6", "xgb_spaced"], key=lambda f: av[f])
    Np = len(yte) // 2
    brng = np.random.default_rng(7)
    gaps = []
    for _ in range(B_BOOT):
        j = brng.integers(0, Np, Np)
        jj = np.r_[j, j + Np]  # resample pairs (windows), keep positive/negative balance
        gaps.append(fast_auc(yte[jj], ens_te[bc][jj]) - fast_auc(yte[jj], ens_te[bx][jj]))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    MAP.append({"arm": arm, "g": g, "n_train_pairs": ntr, "best_cnn_by_val": bc, "best_xgb_by_val": bx, "auroc_best_cnn": float(at[bc]), "auroc_best_xgb": float(at[bx]),
                "gap": float(at[bc] - at[bx]), "ci_lo": float(lo), "ci_hi": float(hi), **{f"ens_{f}": float(at[f]) for f in at}, **{f"val_{f}": float(av[f]) for f in av}})
    TIMES.append({"cell": tag, "seconds": round(time.time() - t1), "elapsed_total_s": round(time.time() - T0)})
    pd.DataFrame(ROWS).to_csv(OUT / "grammar_runs.csv", index=False)
    pd.DataFrame(MAP).to_csv(OUT / "grammar_map.csv", index=False)
    pd.DataFrame(TIMES).to_csv(OUT / "cell_times.csv", index=False)
    print(f"[{time.time()-T0:.0f}s] {tag}: " + " ".join(f"{f} {at[f]:.3f}" for f in at) + f" | best CNN {bc} - best XGB {bx} = {at[bc]-at[bx]:+.3f} [{lo:+.3f},{hi:+.3f}]", flush=True)
    del Xtr, Xva, Xte
if SKIPPED:
    pd.DataFrame(SKIPPED).to_csv(OUT / "skipped_cells.csv", index=False)
    print("SKIPPED CELLS:", SKIPPED)

# %% [markdown]
# ## Apply the precommitted rule and validity gates

# %%
mp = pd.DataFrame(MAP)
dec = {"smoke": SMOKE}
sp = mp[(mp.arm == "spacing") & (mp.n_train_pairs == NTR_BIG)]
beyond = sp[sp.g > 6]
dec["n_cells_beyond6"] = int(len(beyond))
dec["cells_cnn_wins"] = int(((beyond.gap >= 0.05) & (beyond.ci_lo > 0)).sum())
dec["cells_gap_below_0.05"] = int((beyond.gap < 0.05).sum())
dec["gate_a_comp_within_0.03_all_spacing_cells"] = bool((np.abs(sp.ens_xgb_comp - 0.5) <= 0.03).all()) if len(sp) else None
pr = mp[mp.arm == "presence"]
dec["gate_b_presence_ge_0.95"] = bool(len(pr) and pr.auroc_best_cnn.iloc[0] >= 0.95 and pr.auroc_best_xgb.iloc[0] >= 0.95)
if len(beyond) == 7:
    dec["verdict"] = "H1 (CNN wins)" if dec["cells_cnn_wins"] >= 6 else ("H0 (k-mers suffice)" if dec["cells_gap_below_0.05"] >= 6 else "mixed")
else:
    dec["verdict"] = "not evaluable (fewer than 7 primary cells; smoke or time guard)"
json.dump(dec, open(OUT / "decision.json", "w"), indent=1)
print(json.dumps(dec, indent=1))
print(mp[["arm", "g", "n_train_pairs", "auroc_best_cnn", "auroc_best_xgb", "gap", "ci_lo", "ci_hi", "ens_xgb_comp"]].round(3).to_string())
json.dump({"motif_A": MOTIF_A, "motif_B": MOTIF_B, "window": L, "seeds": SEEDS, "n_val_pairs": N_VAL, "n_test_pairs": N_TEST, "n_train_pairs": [NTR_BIG, NTR_SMALL], "max_epochs": MAX_EP,
           "xgb": {"trees": XGB_TREES, "lr": 0.05, "depth": 6, "subsample": 0.8, "colsample": 0.5, "max_bin": 64}, "spaced_masks": SPACED, "bootstrap": B_BOOT, "time_limit_s": TIME_LIMIT_S,
           "smoke": SMOKE, "torch": torch.__version__, "xgboost": xgb.__version__, "device": DEV, "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
