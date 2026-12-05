# %% [markdown]
# # 32 - Learning-curve replication on K562 and T cell (replicates notebook 29 / W4.4)
#
# Gap closed: notebook 29 ran the W4.4 learning-curve grid on GM12878 only (docs/results/learning_curves.md). GM12878 pattern to be tested for replication:
# ShallowCNN-256 ahead of 6-mer XGBoost from 10% of the training data, ShallowCNN-128 ahead only at 100% (+0.009, a tie at 30%), AttnCNN-128 and 8/32-filter CNNs not ahead.
# This notebook re-runs the SAME reduced grid and the SAME precommitted rule on K562 and T cell. Nothing is retuned.
#
# DESIGN (fixed before any run; identical to notebook 29 except where listed under DEVIATIONS):
#   biosamples     : K562 (train 81,079 windows), T cell (train 59,568 windows); same split (train chr1-14,X,Y / val chr15-18 / test chr19-22) and test sets as notebooks 07-15
#   training size  : 1%, 3%, 10%, 30%, 100% of the training windows (class-stratified, nested per seed; same subsampling code and seeds as notebook 29)
#   CNN            : ShallowCNN with 128 and 256 filters; same architecture, optimiser, scheduler, augmentation, early stopping, step floor as notebook 29
#   k-mer model    : XGBoost on 6-mer frequencies, 2 configurations per size chosen on validation AUROC with seed 0 (C0 and Csmall exactly as in notebook 29)
#   seeds          : 3 (0-2), paired by seed; the subsample drawn for a seed is shared by all models
#   learning rate  : 0.003 fixed for all CNNs, sizes and biosamples (the notebook-29 protocol; NOT retuned for K562 or T cell)
#   metric         : GC+CpG-matched test-set AUROC (primary, matched set rebuilt per biosample with the notebook-05/07 procedure), full test-set AUROC alongside
# DEVIATIONS from notebook 29 (all forced by the 2.4 GPU-hour ceiling of this track, stated in advance):
#   1. AttnCNN-128 is DROPPED (it was about 795 s per seed on GM12878, more than the ShallowCNN-256 and 128 together); the AttnCNN row is therefore not replicated.
#   2. ShallowCNN with 8 and 32 filters are DROPPED (they were secondary rows without a precommitted rule in notebook 29 and lost at every size there).
#   3. XGBoost C0 is the notebook-11 validation-selected configuration of THE BIOSAMPLE (K562 and T cell: config B5; GM12878 used its own), the same rule as in notebook 29 ("the notebook-11 selected configuration").
#   Estimated cost from notebook 29 timings, scaled by training-set size: about 1.9 GPU-hours for both biosamples, 3 seeds; smoke run (v1) costs about 0.1-0.15 GPU-hours.
#   Both biosamples run in one kernel, K562 first; a budget guard (BUDGET_S) stops before a seed round that would overrun, and any shortfall is reported, not hidden.
#
# REPLICATION READING (written before any run). For each biosample and each CNN width separately, the outcome is read from that biosample's rule outcome below, compared with GM12878:
#   "holds"      : same rule outcome as GM12878 (ShallowCNN-256: H1 with the CNN ahead from 10% on; ShallowCNN-128: H1 with CNN ahead only at 100%) .
#   "fails"      : ShallowCNN-256 or ShallowCNN-128 is H0a (not CNN ahead at 100%).
#   "different"  : H1 or H0b/partial but with a different crossover size than GM12878 (e.g. ShallowCNN-128 ahead from 30%, or ShallowCNN-256 ahead only at 100% or at 1%/3%).
# Each biosample is reported separately; no pooled claim. Paired-by-seed CNN-minus-XGBoost differences are reported with a 95% t-interval over the 3 seeds (a rough interval, df = 2) next to min-max.
#
# Protocol shared by all models (copied from notebook 29): validation = the FULL validation set at every training size; the test set is never used for any choice.
#   CNN   : AdamW (wd 1e-2), ReduceLROnPlateau on validation AUROC, reverse-complement augmentation and strand-averaged prediction, lr 0.003 fixed, batch 256, early stopping on validation AUROC,
#           patience 8 "pseudo-epochs", cap 60 (one pseudo-epoch = one pass over the subset, but never fewer than 25 optimiser steps).
#   XGBoost: C0 = the notebook-11 selected configuration of the biosample; Csmall = max_depth 4, min_child_weight 5, reg_lambda 50, subsample 0.8, colsample 0.3, lr 0.05; chosen on validation AUROC with seed 0 at each size,
#           then used for the remaining seeds; cap 6,000 trees, patience 100.
#
# PRECOMMITTED READING (written before any run). Primary quantity: GC+CpG-matched the biosample's test-set AUROC (as in notebooks 13-15); the full test set is reported alongside.
# For each training size f and seed s, gap(f,s) = AUROC(ShallowCNN-128, f, s) - AUROC(XGBoost 6-mer, f, s) (paired by seed; same training subset). Let gbar(f) be the seed mean.
#   A size is "CNN ahead" if gap(f,s) > 0 for EVERY seed and gbar(f) >= +0.005; "k-mer ahead" if gap(f,s) < 0 for every seed and gbar(f) <= -0.005; otherwise "tie".
#   H1 (crossover: the CNN edge needs data): "k-mer ahead" or "tie" at BOTH 1% and 3%, and "CNN ahead" at 100%. The crossover size is the smallest size from which the CNN stays "CNN ahead"
#      at all larger sizes in the grid (a bracket between two grid points, not an estimate).
#   H0a (no CNN advantage here): not "CNN ahead" at 100%.
#   H0b (edge at every size): "CNN ahead" at every size including 1% and 3%.
#   Anything else (e.g. CNN ahead at 3% but tie at 1%): reported as "partial", with the table.
#   Applied identically to AttnCNN-128 (second row) and to each filter count (secondary, no rule): the smallest filter count whose 100% gap is "CNN ahead".
#   Saturation (descriptive, no rule on the claim): AUROC gain from 30% to 100% per model family; a gain above +0.005 is reported as "still rising".
#   Limitations stated in advance: 3-5 seeds (a range over seeds from so few runs is a rough indication, shown as min-max, not a CI), one biosample per analysis, one test split of four chromosomes,
#   fixed CNN learning rate, 2-configuration XGBoost search per size, nested class-stratified subsampling, favourable full validation set at small sizes. A failure of H1 does not say CNNs
#   cannot beat k-mers at some data size; a pass does not say why. No claim about motifs or about other biosamples.
# Rules below are copied verbatim from notebook 29, with only the biosample name changed (GM12878 -> K562 / T cell).
# The notebook-29 rule is stated for ShallowCNN-128 and "applied identically" to the other CNN widths; here it is applied to ShallowCNN-128 and ShallowCNN-256.
# No pretrained language models.
#
# AMENDMENT NOTES, dated 2026-12-05 (written after the full run, v2; the precommitted text above is unchanged):
#   A1. The sentence "Applied identically to AttnCNN-128 (second row) and to each filter count (secondary, no rule)" no longer applies: AttnCNN-128 and the 8- and 32-filter CNNs were dropped
#       (DEVIATIONS 1 and 2), so the rule was applied to ShallowCNN-128 (as written) and ShallowCNN-256 only, as the line above says. The "3-5 seeds" wording also resolved to 3 seeds.
#   A2. Seed-truncation risk: BUDGET_S (7,900 s) is a single guard for both biosamples, so a slow K562 round could have cut T cell seeds. It did not: the log has no BUDGET STOP line, both
#       protocol.json files have seeds_completed = [0, 1, 2] and budget_stop_after_seed = null, and n_seeds = 3 in every summary cell (K562 3,340 s, T cell 2,388 s, 5,728 s in total).

# %%
import glob, json, math, os, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.stats import rankdata, t as student_t

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = False  # v1 (timing run) is pushed with SMOKE = True; v2 with False
BIOS = ["k562", "tcell"]
if SMOKE:
    SEEDS, FRACS, FILTERS, ATTN_FILTERS = [0], [0.01, 0.03], [128, 256], []
else:
    SEEDS, FRACS, FILTERS, ATTN_FILTERS = [0, 1, 2], [0.01, 0.03, 0.1, 0.3, 1.0], [128, 256], []
BUDGET_S = 7900  # do not start a seed round that would end past this (2.19 h; the 2.4 GPU-hour ceiling also has to cover the smoke run and start-up)
LR, BS, PATIENCE, MAX_PE, MIN_STEPS = 3e-3, 256, 8, 60, 25
XCAP, XES = 6000, 100
OUT0 = Path("/kaggle/working/results")
OUT0.mkdir(parents=True, exist_ok=True)
m = glob.glob("/kaggle/input/**/k562_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, "smoke", SMOKE, "torch", torch.__version__, "xgboost", xgb.__version__, flush=True)

PROTO = glob.glob("/kaggle/input/**/protocol.json", recursive=True)
SELALL = None
for p in PROTO:
    j = json.load(open(p))
    if "selected" in j and "k562" in j["selected"] and "tcell" in j["selected"]:
        SELALL = {b: j["selected"][b]["params"] for b in BIOS}
assert SELALL, "notebook-11 protocol.json (selected configs) not found; attach kernel irg-11-xgb-wide"
CSMALL = {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.3, "min_child_weight": 5, "reg_lambda": 50.0}
XCFGS = {b: {"C0": SELALL[b], "Csmall": CSMALL} for b in BIOS}
print("xgb configs", XCFGS, flush=True)

# %% [markdown]
# ## Data, features, models

# %%
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i


def encode(seqs):
    return np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


def kmer_features(seqs, k=6):
    X = np.zeros((len(seqs), 4**k), dtype=np.float32)
    for r, s in enumerate(seqs):
        a = LUT[np.frombuffer(s.encode(), dtype=np.uint8)].astype(np.int64)
        n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j : j + n]
            ok &= seg < 4
            idx = idx * 4 + np.where(seg < 4, seg, 0)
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


def matched_mask(gc, oe, y, nb=8, seed=0):  # identical to notebooks 05/07
    rng = np.random.default_rng(seed)
    gb = np.digitize(gc, np.quantile(gc, np.linspace(0, 1, nb + 1)[1:-1]))
    ob = np.digitize(oe, np.quantile(oe, np.linspace(0, 1, nb + 1)[1:-1]))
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


def fast_auc(y, p):
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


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


@torch.no_grad()
def predict(model, X):
    model.eval()
    ps = []
    for i in range(0, len(X), 1024):
        xb = X[i : i + 1024].long()
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            p = (torch.sigmoid(model(onehot_batch(xb))) + torch.sigmoid(model(onehot_batch(revcomp(xb))))) / 2
        ps.append(p.float().cpu())
    return torch.cat(ps).numpy()


def train_cnn(make, Xtr, ytr, Xva, yva, seed):
    """Xtr/Xva uint8 tensors already on DEV. Returns (model, best val AUROC, pseudo-epochs, optimiser steps)."""
    torch.manual_seed(seed)
    model = make().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    n = len(Xtr)
    steps_pe = max(math.ceil(n / BS), MIN_STEPS)
    g = torch.Generator().manual_seed(seed)
    queue, qi = torch.randperm(n, generator=g), 0
    best, best_state, bad, steps = -1.0, None, 0, 0
    for ep in range(MAX_PE):
        model.train()
        for _ in range(steps_pe):
            if qi + BS > len(queue):
                queue, qi = torch.randperm(n, generator=g), 0
            b = queue[qi : qi + BS].to(DEV)
            qi += BS
            xb = Xtr[b].long()
            flip = torch.rand(len(b), device=DEV) < 0.5
            xb = torch.where(flip[:, None], revcomp(xb), xb)
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(onehot_batch(xb)), ytr[b])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            steps += 1
        auc = fast_auc(yva, predict(model, Xva))
        sched.step(auc)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1, steps


def fit_xgb(cfg, seed, Xtr, ytr, Xva, yva):
    clf = xgb.XGBClassifier(n_estimators=100 if SMOKE else XCAP, tree_method="hist", device="cuda" if DEV == "cuda" else "cpu", n_jobs=-1, random_state=seed,
                            early_stopping_rounds=XES, eval_metric="auc", **cfg)
    return clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)


def run_bio(BIO, round_prev):
    OUT = OUT0 / BIO
    OUT.mkdir(parents=True, exist_ok=True)
    XCFG = XCFGS[BIO]
    d = pd.read_parquet(DATA / f"{BIO}_gc_matched.parquet")
    seqs = d.sequence.tolist()
    y = d.label_binary.values.astype(int)
    tr, va, te = [(d.split == s).values for s in ("train", "val", "test")]
    print(f"[{time.time()-T0:.0f}s] {BIO}: train {tr.sum()} (pos {y[tr].sum()}) val {va.sum()} test {te.sum()}", flush=True)
    gc, oe = d.gc.values.astype(np.float64), cpg_oe(seqs)
    yt = y[te]
    SETS = {"full": np.ones(te.sum(), dtype=bool), "gc_cpg_matched": matched_mask(gc[te], oe[te], yt)}
    print("test sets:", {k: int(v.sum()) for k, v in SETS.items()}, flush=True)
    XK = kmer_features(seqs, 6)
    print(f"[{time.time()-T0:.0f}s] 6-mer features {XK.shape}", flush=True)
    ENCX = torch.from_numpy(encode(seqs)).to(DEV)
    tr_idx = np.where(tr)[0]
    va_idx, te_idx = np.where(va)[0], np.where(te)[0]
    Xva_c, Xte_c = ENCX[torch.from_numpy(va_idx).to(DEV)], ENCX[torch.from_numpy(te_idx).to(DEV)]
    yva = y[va_idx]
    ytr_all = y[tr_idx]


    def subset(seed, frac):
        """Class-stratified, nested in frac for a given seed: prefix of a seeded permutation of each class."""
        rng = np.random.default_rng(1000 + seed)
        out = []
        for c in (0, 1):
            ci = np.where(ytr_all == c)[0]
            out.append(rng.permutation(ci)[: max(2, int(round(frac * len(ci))))])
        return tr_idx[np.sort(np.concatenate(out))]

    # ---- Run (seed outermost so that a budget stop leaves equal seeds in every cell)
    ROWS, SEARCH = [], []
    XSEL = {}
    round_s = round_prev


    def record(**kw):
        ROWS.append(kw)
        pd.DataFrame(ROWS).to_csv(OUT / "learning_curves_raw.csv", index=False)


    def evaluate(p):
        return {f"auroc_{k}": fast_auc(yt[mk], p[mk]) for k, mk in SETS.items()}


    stopped_after = None
    for seed in SEEDS:
        t_round = time.time()
        if time.time() - T0 + round_s > BUDGET_S:
            stopped_after = seed - 1
            print(f"BUDGET STOP: next seed round (~{round_s:.0f}s) would pass {BUDGET_S}s; completed seeds {SEEDS[:SEEDS.index(seed)]}", flush=True)
            break
        for frac in FRACS:
            idx = subset(seed, frac)
            ytr_np = y[idx]
            ytr_t = torch.from_numpy(ytr_np).float().to(DEV)
            Xtr_c = ENCX[torch.from_numpy(idx).to(DEV)]
            # XGBoost: the first seed chooses the configuration on validation AUROC; later seeds reuse it
            cands = XCFG if seed == SEEDS[0] else {XSEL[frac]: XCFG[XSEL[frac]]}
            best = None
            xsec = 0
            for cid, cfg in cands.items():
                t1 = time.time()
                clf = fit_xgb(cfg, seed, XK[idx], ytr_np, XK[va_idx], yva)
                v = float(clf.best_score)
                sec = round(time.time() - t1)
                xsec += sec
                SEARCH.append({"seed": seed, "frac": frac, "config": cid, "auroc_val": v, "best_iteration": int(clf.best_iteration), "hit_cap": int(clf.best_iteration) >= XCAP - 5, "seconds": sec})
                if best is None or v > best[0]:
                    best = (v, cid, clf)
                else:
                    del clf
            v, cid, clf = best
            XSEL.setdefault(frac, cid)
            row = evaluate(clf.predict_proba(XK[te_idx])[:, 1])
            record(seed=seed, frac=frac, n_train=len(idx), family="xgb_6mer", filters=0, config=cid, auroc_val=v, epochs=int(clf.best_iteration), steps=0, n_params=0, seconds=xsec, **row)
            pd.DataFrame(SEARCH).to_csv(OUT / "xgb_search.csv", index=False)
            print(f"[{time.time()-T0:.0f}s] seed{seed} f={frac} xgb {cid}: val {v:.4f} matched {row['auroc_gc_cpg_matched']:.4f} full {row['auroc_full']:.4f} ({xsec}s)", flush=True)
            del clf
            runs = [("shallow_cnn", nf, (lambda nf=nf: ShallowCNN(nf))) for nf in FILTERS] + [("attn_cnn", nf, (lambda nf=nf: AttnCNN(nf))) for nf in ATTN_FILTERS]
            for fam, nf, make in runs:
                t1 = time.time()
                model, bv, nep, steps = train_cnn(make, Xtr_c, ytr_t, Xva_c, yva, seed)
                row = evaluate(predict(model, Xte_c))
                record(seed=seed, frac=frac, n_train=len(idx), family=fam, filters=nf, config=f"lr{LR:g}", auroc_val=bv, epochs=nep, steps=steps,
                       n_params=sum(q.numel() for q in model.parameters()), seconds=round(time.time() - t1), **row)
                print(f"[{time.time()-T0:.0f}s] seed{seed} f={frac} {fam}-{nf}: val {bv:.4f} matched {row['auroc_gc_cpg_matched']:.4f} full {row['auroc_full']:.4f} ({nep} pe, {steps} steps, {time.time()-t1:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()
            del Xtr_c
        round_s = max(round_s, time.time() - t_round)
        print(f"[{time.time()-T0:.0f}s] seed {seed} round took {time.time()-t_round:.0f}s", flush=True)

    # ---- Summary and precommitted rule
    R = pd.DataFrame(ROWS)
    R["model"] = np.where(R.family == "xgb_6mer", "xgb_6mer", R.family + "_" + R.filters.astype(str))
    done_seeds = sorted(R.seed.unique().tolist())
    tab = R.groupby(["model", "frac"]).agg(n_seeds=("seed", "nunique"), n_train=("n_train", "mean"), matched=("auroc_gc_cpg_matched", "mean"), matched_min=("auroc_gc_cpg_matched", "min"),
                                          matched_max=("auroc_gc_cpg_matched", "max"), full=("auroc_full", "mean"), val=("auroc_val", "mean"), seconds=("seconds", "sum")).reset_index()
    tab.to_csv(OUT / "learning_curves_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.round(4).to_string(index=False))


    def verdict(cnn_model, setname="auroc_gc_cpg_matched"):
        out = {}
        for f in FRACS:
            a = R[(R.model == cnn_model) & (R.frac == f)].set_index("seed")[setname]
            b = R[(R.model == "xgb_6mer") & (R.frac == f)].set_index("seed")[setname]
            s = a.index.intersection(b.index)
            if len(s) == 0:
                continue
            g = (a[s] - b[s]).values
            lab = "CNN ahead" if (g > 0).all() and g.mean() >= 0.005 else ("k-mer ahead" if (g < 0).all() and g.mean() <= -0.005 else "tie")
            h = float(student_t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / math.sqrt(len(g))) if len(g) > 1 else float("nan")
            out[f] = {"gap_mean": float(g.mean()), "ci95_lo": float(g.mean() - h), "ci95_hi": float(g.mean() + h), "gap_min": float(g.min()), "gap_max": float(g.max()), "n_seeds": int(len(s)), "label": lab}
        return out


    def crossover(v):
        fs = sorted(v)
        ahead = [v[f]["label"] == "CNN ahead" for f in fs]
        for i in range(len(fs)):
            if all(ahead[i:]):
                return fs[i]
        return None


    RULE = {}
    for cm in [c for c in R.model.unique() if c.startswith(("shallow_cnn_", "attn_cnn_"))]:
        v = verdict(cm)
        vf = verdict(cm, "auroc_full")
        lo = [v[f]["label"] for f in (0.01, 0.03) if f in v]
        top = v.get(1.0, {}).get("label")
        if top != "CNN ahead":
            outcome = "H0a (not CNN ahead at 100%)"
        elif len(lo) == 2 and all(l == "CNN ahead" for l in lo) and all(x["label"] == "CNN ahead" for x in v.values()):
            outcome = "H0b (CNN ahead at every size incl. 1% and 3%)"
        elif len(lo) == 2 and all(l != "CNN ahead" for l in lo):
            outcome = "H1 (crossover)"
        else:
            outcome = "partial"
        RULE[cm] = {"matched": v, "full": vf, "crossover_size": crossover(v), "outcome": outcome}
        print(cm, "->", outcome, "| crossover from frac", crossover(v), "|", {f: (round(x["gap_mean"], 4), x["label"]) for f, x in v.items()}, flush=True)
    sat = {}
    for mdl in R.model.unique():
        s = tab[tab.model == mdl].set_index("frac").matched
        if 0.3 in s.index and 1.0 in s.index:
            sat[mdl] = float(s[1.0] - s[0.3])
    print("matched AUROC gain 30% -> 100%:", {k: round(v, 4) for k, v in sat.items()})
    json.dump({"smoke": SMOKE, "seeds_requested": SEEDS, "seeds_completed": done_seeds, "budget_stop_after_seed": stopped_after, "fracs": FRACS, "filters": FILTERS, "attn_filters": ATTN_FILTERS,
               "lr": LR, "batch": BS, "patience": PATIENCE, "max_pseudo_epochs": MAX_PE, "min_steps_per_pseudo_epoch": MIN_STEPS, "xgb_configs": XCFG, "xgb_selected_per_frac": {str(k): v for k, v in XSEL.items()},
               "xgb_cap": XCAP, "xgb_patience": XES, "rule": {k: {**v, "matched": {str(f): x for f, x in v["matched"].items()}, "full": {str(f): x for f, x in v["full"].items()}} for k, v in RULE.items()},
               "gain_30_to_100_matched": sat, "device": DEV, "torch": torch.__version__, "xgboost": xgb.__version__, "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
    print("done", round(time.time() - T0), "s")
    return round_s, RULE, tab, sat


# %% [markdown]
# ## Run both biosamples

# %%
RES = {}
round_s = 0.0
for BIO in BIOS:
    print(f"==== {BIO} ====", flush=True)
    round_s, RULE_b, tab_b, sat_b = run_bio(BIO, round_s)
    RES[BIO] = RULE_b
print("done all", round(time.time() - T0), "s")
