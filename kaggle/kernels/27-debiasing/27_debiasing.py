# %% [markdown]
# # 27 - Does training-time debiasing against GC / CpG help or hurt? (W4.2, supplement)
#
# Background: notebooks 05, 08 and 13 show that GC and CpG o/e carry much of the signal, and that AUROC on a GC+CpG-matched test set is 0.09-0.17 lower
# than on the full test set. Question here: if the composition shortcut is removed at TRAINING time, does composition-controlled performance improve,
# and what does it cost on the full set and per element class (PLS / pELS / dELS vs background)?
# Caveat stated first: CpG richness may be real promoter signal (PLS requires H3K4me3, deposited at unmethylated CpG-rich sites; background knowledge, not
# tested here). Removing it can therefore remove true signal, so the full-set and per-class drops are reported next to the matched-set result.
#
# Arms (same data, split and recipe as notebooks 07-15; biosamples K562 and GM12878; seeds are recorded in protocol.json):
#   baseline : ShallowCNN (notebook-07 architecture) trained as usual.
#   grl      : same CNN plus an adversary on the pooled conv features that predicts the GC bin (8 quantile bins) and the CpG o/e bin (8 bins),
#              behind a gradient-reversal layer (lambda ramped 0 -> 1 over 3 epochs). The adversary sees ALL training windows, so it also pushes against the
#              label-correlated part of composition; this is a known limitation of plain gradient reversal.
#   reweight : per-window weight w = P(y) / P(y | joint GC x CpG bin) on the 8x8 training bins (clipped at 20), making label independent of bin.
#   matched  : training set subsampled to equal positives and negatives in every 8x8 GC x CpG cell (smaller training set).
# XGBoost control (6-mer frequencies, notebook-11 selected configuration, same early-stopping rule): baseline, reweight (sample_weight), matched. Gradient reversal
# has no XGBoost analogue, so the fair control covers two of the three arms only.
# Checkpoint / early-stopping selection for EVERY arm and both families uses AUROC on the GC+CpG-matched VALIDATION subset (not the plain validation set,
# which would re-select for the shortcut). Test chromosomes 19-22 are never used for selection.
#
# PRECOMMITTED READING (written before any run):
#  Primary outcome: ensemble (seed-averaged probability) AUROC on the GC+CpG-matched TEST set, arm minus baseline, 95% window bootstrap (500 replicates).
#  H1 (debiasing helps under composition control): at least one CNN arm has a gain whose interval lower bound is > 0 in BOTH biosamples.
#  H0 (no benefit): no CNN arm has a lower bound > 0 in either biosample.
#  Mixed otherwise (gain in one biosample only), reported as "partly", with the sizes.
#  A gain of that kind that is also matched by the same-arm XGBoost gain is reported as "not CNN-specific" (descriptive, no rule).
#  Also reported, no rule: full-test-set AUROC drop (arm minus baseline) with interval; per-class AUROC vs background on full and matched subsets with intervals;
#  linear-probe R2 of GC and CpG o/e from the CNN pooled features (fitted on validation, scored on test) for baseline vs each arm, as a check that the arm
#  actually removes composition information from the representation; AUROC of a [GC, CpG o/e] logistic regression as the composition-only reference.
#  A full-set drop does not by itself show the arm removed a shortcut: it may also have removed real signal (notably CpG for PLS). A matched-set gain does not show
#  the remaining signal is regulatory, since the labels are annotations (see docs/research/novelty_and_next_experiments.md section 5).
#  Limitations stated in advance: one CNN architecture, few seeds, fixed learning rate (1e-3) and no per-arm tuning, adversary strength not swept, 8x8 bins,
#  four test chromosomes, bootstrap intervals do not include training-seed variance.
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
BIOS = ["k562", "gm12878"]
SEEDS = [0] if SMOKE else [0, 1, 2]
B_BOOT = 20 if SMOKE else 500
MAX_EP, PAT, BS, LR = (2, 2, 256, 1e-3) if SMOKE else (30, 5, 256, 1e-3)
XCAP, XES = (30, 5) if SMOKE else (3000, 50)
NB = 8
CLIP = 20.0
CMAP = {"non-regulatory": 0, "PLS": 1, "pELS": 2, "dELS": 3}
CLASSES = ["background", "PLS", "pELS", "dELS"]
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("/kaggle/working/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
m = glob.glob("/kaggle/input/**/tcell_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
XDEV = "cuda" if DEV == "cuda" else "cpu"
print("device", DEV, "smoke", SMOKE, "xgboost", xgb.__version__, "torch", torch.__version__)

PROTO = glob.glob("/kaggle/input/**/protocol.json", recursive=True)
SEL = {}
for p in PROTO:
    j = json.load(open(p))
    if "selected" in j:
        SEL = {b: j["selected"][b]["params"] for b in BIOS}
assert SEL, "notebook-11 protocol.json not found (attach kernel irg-11-xgb-wide)"
print("notebook-11 selected configs:", SEL)

# %% [markdown]
# ## Helpers

# %%
LUT = np.full(256, -1, dtype=np.int64)
ENC = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i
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


def qbins(v, ref, nb=NB):
    """Quantile bin index of v using edges computed on ref (training set)."""
    return np.digitize(v, np.quantile(ref, np.linspace(0, 1, nb + 1)[1:-1]))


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


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class ShallowCNN(nn.Module):
    def __init__(self, n_filters=128, k=15, adversary=False):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters, 1)
        self.adv = nn.Sequential(nn.Linear(n_filters, 64), nn.ReLU(), nn.Linear(64, 2 * NB)) if adversary else None

    def feats(self, x):
        return F.relu(self.conv(x)).amax(-1)

    def forward(self, x, lam=0.0):
        h = self.feats(x)
        y = self.fc(self.drop(h)).squeeze(-1)
        if self.adv is not None and self.training:
            return y, self.adv(GradRev.apply(h, lam))
        return y


@torch.no_grad()
def cnn_predict(model, X, feats=False):
    model.eval()
    ps, fs = [], []
    for i in range(0, len(X), 1024):
        xb = X[i : i + 1024].to(DEV).long()
        p = (torch.sigmoid(model(onehot_batch(xb))) + torch.sigmoid(model(onehot_batch(revcomp(xb))))) / 2
        ps.append(p.float().cpu())
        if feats:
            fs.append(model.feats(onehot_batch(xb)).float().cpu())
    return (torch.cat(ps).numpy(), torch.cat(fs).numpy()) if feats else torch.cat(ps).numpy()


def train_cnn(arm, Xtr, ytr, wtr, btr, Xva, yva, mva, seed):
    """arm in baseline / reweight / matched / grl. Checkpoint chosen on matched-validation AUROC (mva = boolean mask over val)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ShallowCNN(adversary=(arm == "grl")).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    yt, wt, bt = torch.from_numpy(ytr).float(), torch.from_numpy(wtr).float(), torch.from_numpy(btr).long()
    best, best_state, bad, ep = -1.0, None, 0, 0
    for ep in range(MAX_EP):
        model.train()
        lam = min(1.0, ep / 3.0) if arm == "grl" else 0.0
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), BS):
            b = perm[i : i + BS]
            xb = Xtr[b].to(DEV).long()
            flip = torch.rand(len(b), device=DEV) < 0.5
            xb = torch.where(flip[:, None], revcomp(xb), xb)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                if arm == "grl":
                    logit, adv = model(onehot_batch(xb), lam)
                    loss = (F.binary_cross_entropy_with_logits(logit, yt[b].to(DEV), reduction="none") * wt[b].to(DEV)).mean()
                    bb = bt[b].to(DEV)
                    loss = loss + F.cross_entropy(adv[:, :NB].float(), bb[:, 0]) + F.cross_entropy(adv[:, NB:].float(), bb[:, 1])
                else:
                    loss = (F.binary_cross_entropy_with_logits(model(onehot_batch(xb)), yt[b].to(DEV), reduction="none") * wt[b].to(DEV)).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        pv = cnn_predict(model, Xva)
        auc = fast_auc(yva[mva], pv[mva])
        sched.step(auc)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PAT:
                break
    model.load_state_dict(best_state)
    return model, float(best), ep + 1


# %% [markdown]
# ## Run

# %%
ARMS_CNN = ["baseline", "grl", "reweight", "matched"]
ARMS_XGB = ["baseline", "reweight", "matched"]
TRAIN_LOG, PROBE, REF, GAPS, AUCS = [], [], [], [], []
for b in BIOS:
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet")
    if SMOKE:
        d = d.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 1500), random_state=0)).reset_index(drop=True)
    d["cls"] = d.classification.map(CMAP)
    assert d.cls.notna().all(), d.classification.unique()
    seqs = d.sequence.tolist()
    y = d.label_binary.values.astype(int)
    cls = d.cls.values.astype(int)
    tr, va, te = [(d.split == s).values for s in ("train", "val", "test")]
    gc, oe = d.gc.values.astype(np.float64), cpg_oe(seqs).astype(np.float64)
    gcb, oeb = qbins(gc, gc[tr]), qbins(oe, oe[tr])
    cell = gcb * NB + oeb
    # weights: P(y)/P(y|cell) on training windows, clipped
    ytr = y[tr]
    py = np.array([(ytr == 0).mean(), (ytr == 1).mean()])
    ctr = cell[tr]
    w_tr = np.ones(tr.sum(), dtype=np.float32)
    for u in np.unique(ctr):
        mk = ctr == u
        for yy in (0, 1):
            n_yc = (mk & (ytr == yy)).sum()
            if n_yc:
                w_tr[mk & (ytr == yy)] = min(CLIP, py[yy] / (n_yc / mk.sum()))
    # matched-negative training subset: equal pos/neg in every 8x8 cell
    keep_m = np.zeros(tr.sum(), dtype=bool)
    rng = np.random.default_rng(0)
    for u in np.unique(ctr):
        pi, ni = np.where((ctr == u) & (ytr == 1))[0], np.where((ctr == u) & (ytr == 0))[0]
        n = min(len(pi), len(ni))
        if n:
            keep_m[rng.choice(pi, n, replace=False)] = True
            keep_m[rng.choice(ni, n, replace=False)] = True
    yv, yt = y[va], y[te]
    mva = matched_mask([gc[va], oe[va]], yv, NB)
    cte = cls[te]
    sets = {"full": np.ones(te.sum(), dtype=bool), "matched": matched_mask([gc[te], oe[te]], yt, NB)}
    for c in (1, 2, 3):
        sub = (cte == c) | (cte == 0)
        keep = np.zeros(te.sum(), dtype=bool)
        idx = np.where(sub)[0]
        km = matched_mask([gc[te][idx], oe[te][idx]], (cte[idx] == c).astype(int), NB)
        keep[idx[km]] = True
        sets[f"{CLASSES[c]}_vs_bg_full"] = sub
        sets[f"{CLASSES[c]}_vs_bg_matched"] = keep
    # classes-as-binary labels per subset
    ysub = {n: (yt if n in ("full", "matched") else (cte == CLASSES.index(n.split("_vs_")[0])).astype(int)) for n in sets}
    print(f"[{time.time()-T0:.0f}s] {b}: train {tr.sum()} (matched arm {keep_m.sum()}) val {va.sum()} (matched {mva.sum()}) test {te.sum()}; subset sizes "
          + ", ".join(f"{k} {int(v.sum())}" for k, v in sets.items()), flush=True)
    print(f"  weights: mean {w_tr.mean():.2f} max {w_tr.max():.2f}; frac clipped {(w_tr >= CLIP - 1e-6).mean():.3f}")
    # composition-only reference
    lr = LogisticRegression(max_iter=1000).fit(np.c_[gc[tr], oe[tr]], ytr)
    pc = lr.predict_proba(np.c_[gc[te], oe[te]])[:, 1]
    for n, mk in sets.items():
        REF.append({"biosample": b, "set": n, "n": int(mk.sum()), "auroc_gc_cpg_lr": float(fast_auc(ysub[n][mk], pc[mk]))})
    pd.DataFrame(REF).to_csv(OUT / "composition_reference.csv", index=False)

    PRED = {}
    # ---- CNN arms
    X = torch.from_numpy(np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs]))
    Xtr_all, Xva, Xte = X[tr], X[va], X[te]
    btr = np.c_[gcb[tr], oeb[tr]]
    for arm in ARMS_CNN:
        sel = keep_m if arm == "matched" else np.ones(tr.sum(), dtype=bool)
        w = w_tr[sel] if arm == "reweight" else np.ones(sel.sum(), dtype=np.float32)
        P = []
        for seed in SEEDS:
            t1 = time.time()
            model, bv, nep = train_cnn(arm, Xtr_all[torch.from_numpy(sel)], ytr[sel], w, btr[sel], Xva, yv, mva, seed)
            p, f_va = cnn_predict(model, Xte, feats=True)
            _, f_v = cnn_predict(model, Xva, feats=True)
            P.append(p)
            torch.save({k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("adv")}, MODELS_DIR / f"{b}_cnn_{arm}_s{seed}.pt")
            TRAIN_LOG.append({"biosample": b, "family": "cnn", "arm": arm, "seed": seed, "n_train": int(sel.sum()), "epochs": nep, "hit_cap": nep >= MAX_EP,
                              "auroc_val_matched": bv, "auroc_test_full": float(fast_auc(yt, p)), "auroc_test_matched": float(fast_auc(yt[sets["matched"]], p[sets["matched"]])),
                              "seconds": round(time.time() - t1)})
            # linear probe of composition from pooled features: fit on val, score on test
            for nm, tgt in (("gc", gc), ("cpg_oe", oe)):
                r = Ridge(alpha=1.0).fit(f_v, tgt[va])
                PROBE.append({"biosample": b, "arm": arm, "seed": seed, "target": nm, "r2_test": float(r2_score(tgt[te], r.predict(f_va)))})
            print(f"[{time.time()-T0:.0f}s] {b} cnn/{arm} s{seed}: val-matched {bv:.4f} test full {TRAIN_LOG[-1]['auroc_test_full']:.4f} matched {TRAIN_LOG[-1]['auroc_test_matched']:.4f} ({nep} ep, {TRAIN_LOG[-1]['seconds']}s)", flush=True)
            del model
            torch.cuda.empty_cache()
            pd.DataFrame(TRAIN_LOG).to_csv(OUT / "train_log.csv", index=False)
            pd.DataFrame(PROBE).to_csv(OUT / "probe_r2.csv", index=False)
        PRED[("cnn", arm)] = np.mean(P, axis=0)
        PRED[("cnn", arm, "seeds")] = P
    del X, Xtr_all, Xva, Xte
    # ---- XGBoost arms (6-mer frequencies)
    K = kmer_features(seqs, 6)
    Ktr, Kva, Kte = K[tr], K[va], K[te]
    for arm in ARMS_XGB:
        sel = keep_m if arm == "matched" else np.ones(tr.sum(), dtype=bool)
        w = w_tr[sel] if arm == "reweight" else None
        P = []
        for seed in SEEDS:
            t1 = time.time()
            clf = xgb.XGBClassifier(n_estimators=XCAP, tree_method="hist", device=XDEV, n_jobs=-1, random_state=seed, max_bin=64,
                                    early_stopping_rounds=XES, eval_metric="auc", **SEL[b])
            clf.fit(Ktr[sel], ytr[sel], sample_weight=w, eval_set=[(Kva[mva], yv[mva])], verbose=False)
            p = clf.predict_proba(Kte)[:, 1]
            P.append(p)
            clf.save_model(str(MODELS_DIR / f"{b}_xgb_{arm}_s{seed}.ubj"))
            TRAIN_LOG.append({"biosample": b, "family": "xgb", "arm": arm, "seed": seed, "n_train": int(sel.sum()), "epochs": int(clf.best_iteration), "hit_cap": int(clf.best_iteration) >= XCAP - 5,
                              "auroc_val_matched": float(clf.best_score), "auroc_test_full": float(fast_auc(yt, p)), "auroc_test_matched": float(fast_auc(yt[sets["matched"]], p[sets["matched"]])),
                              "seconds": round(time.time() - t1)})
            print(f"[{time.time()-T0:.0f}s] {b} xgb/{arm} s{seed}: val-matched {clf.best_score:.4f} iters {clf.best_iteration} test full {TRAIN_LOG[-1]['auroc_test_full']:.4f} matched {TRAIN_LOG[-1]['auroc_test_matched']:.4f}", flush=True)
            del clf
            pd.DataFrame(TRAIN_LOG).to_csv(OUT / "train_log.csv", index=False)
        PRED[("xgb", arm)] = np.mean(P, axis=0)
    del K, Ktr, Kva, Kte
    # ---- ensemble AUROC and paired window bootstrap (arm - baseline), per subset
    fams = {"cnn": ARMS_CNN, "xgb": ARMS_XGB}
    for n, mk in sets.items():
        idx = np.where(mk)[0]
        ys = ysub[n]
        for fam, arms in fams.items():
            for arm in arms:
                AUCS.append({"biosample": b, "family": fam, "arm": arm, "set": n, "n": int(len(idx)), "auroc_ensemble": float(fast_auc(ys[idx], PRED[(fam, arm)][idx]))})
        brng = np.random.default_rng(7)
        boots = {(fam, arm): [] for fam, arms in fams.items() for arm in arms[1:]}
        for _ in range(B_BOOT):
            j = brng.choice(idx, len(idx), replace=True)
            for fam, arms in fams.items():
                a0 = fast_auc(ys[j], PRED[(fam, "baseline")][j])
                for arm in arms[1:]:
                    boots[(fam, arm)].append(fast_auc(ys[j], PRED[(fam, arm)][j]) - a0)
        for (fam, arm), bs in boots.items():
            pt = fast_auc(ys[idx], PRED[(fam, arm)][idx]) - fast_auc(ys[idx], PRED[(fam, "baseline")][idx])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            GAPS.append({"biosample": b, "family": fam, "arm": arm, "set": n, "n": int(len(idx)), "gain_vs_baseline": float(pt), "ci_lo": float(lo), "ci_hi": float(hi),
                         "excludes0": bool(lo > 0 or hi < 0)})
    pd.DataFrame(AUCS).to_csv(OUT / "auroc_ensemble.csv", index=False)
    pd.DataFrame(GAPS).to_csv(OUT / "gains.csv", index=False)
    pd.DataFrame({"id": d.id.values[te], "y": yt, "cls": cte, **{f"{k[0]}__{k[1]}": v.astype(np.float32) for k, v in PRED.items() if len(k) == 2}}).to_parquet(OUT / f"preds_{b}.parquet", index=False)
    g = pd.DataFrame(GAPS)
    print(g[(g.biosample == b) & g.set.isin(["full", "matched"])].round(4).to_string(index=False), flush=True)

json.dump({"biosamples": BIOS, "seeds": SEEDS, "smoke": SMOKE, "cnn": {"lr": LR, "max_epochs": MAX_EP, "patience": PAT, "batch": BS, "grl_lambda_ramp_epochs": 3},
           "xgb": {"cap": XCAP, "early_stopping": XES, "max_bin": 64, "configs": SEL}, "bins": NB, "weight_clip": CLIP, "bootstrap": B_BOOT,
           "checkpoint_selection": "AUROC on GC+CpG-matched validation subset (all arms, both families)", "torch": torch.__version__, "xgboost": xgb.__version__,
           "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
