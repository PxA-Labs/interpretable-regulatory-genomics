"""Experiment 44: stratified cluster-control redraws (hardening the W3.3 residual).

Precommitted design and rules: docs/research/cluster_redraws_plan.md. This script trains once
and reports per draw; the aggregate R1 verdict needs all three biosamples.

Usage: python redraws.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional per-split row cap (smoke only)

Protocol (matching run 26 / cluster_control_w33.md as closely as the committed artefacts allow):
- Models trained ONCE per biosample on the chromosome split (plan: "re-train the 2 models x
  3 biosamples x 3 seeds once and score all assignments from them"):
  tuned 6-mer XGBoost with the run-26 tuned config (protocol.json of run 26; cap 1,000 trees,
  early stopping 50) at seeds 0/1/2, and the template ShallowCNN (128 filters, kernel width 15,
  lr 1e-3, AdamW wd 0.01, batch 256, 20-epoch cap, patience 5) at seeds 0/1/2.
- 5 independent stratified re-assignments per tau, drawn with the run-31 procedure: greedy
  placement of clusters (descending size) into the split minimising the squared size-and-
  positive-count deficit J, then up to 200,000 local-search moves/swaps accepted only if J
  falls; targets are the chromosome split sizes and positive counts (positive rate 0.500).
- Taus: 0.15, 0.20, 0.30. DEVIATION from the plan: tau = 0.25 is not available in
  PxALabs/irg-cluster-assignments (columns: tau 0.1/0.15/0.2/0.3/0.5); 0.30 is the nearest
  available and is used instead.
- Gap = chromosome-split AUROC minus stratified-cluster AUROC (ensemble over 3 seeds, full
  test set), with a 95% percentile interval from a cluster bootstrap (500 replicates, the two
  test sets resampled independently by cluster).
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/clus
(PxALabs/irg-cluster-assignments).
Outputs: one JSON -> PxALabs/irg-cim-runs as {bio}_clusterredraws.json; CNN safetensors and
XGBoost ubj -> PxALabs/irg-cim-models under exp44/.
"""
import json, os, subprocess, sys, time

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
api = HfApi(token=tokn)

SEEDS = [0, 1, 2]
TAUS = [0.15, 0.20, 0.30]  # plan asked 0.15/0.20/0.25; 0.25 unavailable -> 0.30 (see header)
DRAW_SEEDS = [0, 1, 2, 3, 4]
LS_ITERS = 200000
BOOT = 500
# tuned 6-mer XGBoost configs, verbatim from run-26/31 protocol.json
XGB_CONFIG = {
    "tcell": {"max_depth": 8, "learning_rate": 0.1, "subsample": 0.6, "colsample_bytree": 0.1, "min_child_weight": 5, "reg_lambda": 100.0},
    "k562": {"max_depth": 8, "learning_rate": 0.1, "subsample": 0.6, "colsample_bytree": 0.1, "min_child_weight": 5, "reg_lambda": 100.0},
    "gm12878": {"max_depth": 8, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 0.3, "min_child_weight": 1, "reg_lambda": 20.0},
}
XGB_CAP, XGB_ES = 1000, 50
BATCH, EPOCHS, PATIENCE, LR, WD, KW, NF = 256, 20, 5, 1e-3, 0.01, 15, 128
TAU_COL = {0.15: "cluster_tau0.15", 0.20: "cluster_tau0.2", 0.30: "cluster_tau0.3"}
if SMOKE:  # tiny version: smoke only checks plumbing
    DRAW_SEEDS, LS_ITERS, BOOT, EPOCHS, XGB_CAP = [0, 1], 2000, 50, 2, 20


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:  # cap every split (balanced), like the template smoke
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)

# ---- cluster assignments (join on window id; assert a 1:1 match on the kept rows) ----
c_all = pd.read_csv(f"/input/clus/assignments/clusters_{bio}.csv.gz")
if not SMOKE:  # full run: the two files must cover exactly the same windows
    assert set(d.id) == set(c_all.id) and len(c_all) == len(d), "window/cluster id sets differ"
c = c_all.set_index("id").loc[d.id.values].reset_index()
assert (c.id.values == d.id.values).all() and not c.id.duplicated().any()
CL = {tau: c[col].values for tau, col in TAU_COL.items()}
CHRSPL = d.split.values  # chromosome split: train chr1-14,X,Y / val chr15-18 / test chr19-22

XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
tr, va, te = [(CHRSPL == s) for s in ("train", "val", "test")]


def cpg_oe(ss):
    out = np.zeros(len(ss), dtype=np.float32)
    for i, s in enumerate(ss):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)


def matched_mask(gcv, oev, y, nb=8, mseed=0):
    rng = np.random.default_rng(mseed)
    gb = np.digitize(gcv, np.quantile(gcv, np.linspace(0, 1, nb + 1)[1:-1]))
    ob = np.digitize(oev, np.quantile(oev, np.linspace(0, 1, nb + 1)[1:-1]))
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
    n1 = y.sum(); n0 = len(y) - n1; rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class ShallowCNN(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, KW, padding=KW // 2)
        self.fc = nn.Linear(nf, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2])).max(dim=2).values)
        return self.fc(h).squeeze(-1)


@torch.no_grad()
def predict(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


def train_cnn(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = ShallowCNN(NF).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    tri = np.where(tr)[0]; vai = np.where(va)[0]
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(model, vai)
        auc = fast_auc(Y[vai], pv)
        if auc > best: best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE: break
    model.load_state_dict(best_state)
    pall = predict(model, np.arange(len(Y)))
    return best, best_state, pall


def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        cf = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = cf / max(cf.sum(), 1)
    return Xf


def train_xgb(seed):
    KM = kmer_features(XI)
    dtr = xgb.QuantileDMatrix(KM[tr], Y[tr], max_bin=128)
    dva = xgb.QuantileDMatrix(KM[va], Y[va], ref=dtr, max_bin=128)
    dall = xgb.QuantileDMatrix(KM, ref=dtr, max_bin=128)
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": seed, "max_bin": 128, **XGB_CONFIG[bio]}
    bst = xgb.train(p, dtr, num_boost_round=XGB_CAP, evals=[(dva, "val")],
                    early_stopping_rounds=XGB_ES, verbose_eval=False)
    return (float(bst.best_score), int(bst.best_iteration) + 1,
            bst.predict(dall, iteration_range=(0, int(bst.best_iteration) + 1)), bst)


# ---- stratified re-assignment (run-31 procedure) ----
def stratified_assign(cluster_ids, seed):
    """Whole clusters -> one split; targets = chromosome split size and positive count.
    Greedy descending-size placement minimising J, then local search (moves/swaps, only if
    J falls, up to LS_ITERS iterations). Returns split label per window (0/1/2) and cost J."""
    rng = np.random.default_rng(seed)
    cl = pd.factorize(cluster_ids)[0]
    K = cl.max() + 1
    csize = np.bincount(cl, minlength=K).astype(np.int64)
    cpos = np.bincount(cl, weights=Y, minlength=K).astype(np.int64)
    order = np.argsort(-csize)
    target_n = np.array([tr.sum(), va.sum(), te.sum()], dtype=np.float64)
    target_p = np.array([Y[tr].sum(), Y[va].sum(), Y[te].sum()], dtype=np.float64)
    sn = np.zeros(3, dtype=np.int64); sp = np.zeros(3, dtype=np.int64)
    assign = np.full(K, -1, dtype=np.int64)

    def J(sn_, sp_):
        return float((((sn_ - target_n) / target_n) ** 2).sum() + (((sp_ - target_p) / target_p) ** 2).sum())

    for k in order:  # greedy: place each cluster where it minimises the resulting J
        best_j, best_s = None, None
        for s in range(3):
            sn[s] += csize[k]; sp[s] += cpos[k]
            j = J(sn, sp)
            if best_j is None or j < best_j: best_j, best_s = j, s
            sn[s] -= csize[k]; sp[s] -= cpos[k]
        assign[k] = best_s; sn[best_s] += csize[k]; sp[best_s] += cpos[k]
    members = [np.where(assign == s)[0] for s in range(3)]
    for it in range(LS_ITERS):
        cur = J(sn, sp)
        if cur <= 1e-12: break
        k = int(rng.integers(K)); s1 = int(assign[k]); s2 = int(rng.integers(3))
        if s2 == s1: continue
        # try move k -> s2
        sn2, sp2 = sn.copy(), sp.copy()
        sn2[s1] -= csize[k]; sp2[s1] -= cpos[k]; sn2[s2] += csize[k]; sp2[s2] += cpos[k]
        jm = J(sn2, sp2)
        jd, kd, sn3, sp3 = jm, -1, None, None
        # try swap with a random cluster of s2
        if len(members[s2]):
            kd = members[s2][int(rng.integers(len(members[s2])))]
            sn3, sp3 = sn.copy(), sp.copy()
            sn3[s1] += csize[kd] - csize[k]; sp3[s1] += cpos[kd] - cpos[k]
            sn3[s2] += csize[k] - csize[kd]; sp3[s2] += cpos[k] - cpos[kd]
            jd = J(sn3, sp3)
        if jm <= cur and jm <= jd:
            assign[k] = s2; sn, sp = sn2, sp2
            members[s1] = members[s1][members[s1] != k]; members[s2] = np.append(members[s2], k)
        elif jd <= cur and kd >= 0:
            assign[k], assign[kd] = s2, s1
            members[s1][members[s1] == k] = kd; members[s2][members[s2] == kd] = k
            sn, sp = sn3, sp3
    return assign[cl], J(sn, sp)


def cluster_bootstrap_gap(y_c, p_c, cl_c, y_s, p_s, cl_s, seed=0, reps=BOOT):
    """95% percentile interval of (chr auc - strat auc); test sets resampled independently
    by cluster (declared deviation of W3.3: no window-level pairing)."""
    rng = np.random.default_rng(seed)
    uc_c = np.unique(cl_c); idxc = {u: np.where(cl_c == u)[0] for u in uc_c}
    uc_s = np.unique(cl_s); idxs = {u: np.where(cl_s == u)[0] for u in uc_s}
    gaps = np.empty(reps)
    for b in range(reps):
        pick = rng.choice(uc_c, len(uc_c), replace=True)
        ic = np.concatenate([idxc[u] for u in pick])
        pick = rng.choice(uc_s, len(uc_s), replace=True)
        isc = np.concatenate([idxs[u] for u in pick])
        gaps[b] = fast_auc(y_c[ic], p_c[ic]) - fast_auc(y_s[isc], p_s[isc])
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


print(bio, "windows", len(d), "train/val/test", tr.sum(), va.sum(), te.sum(), flush=True)
t0 = time.time()
# ---- train once per biosample, predict on every window ----
P = {"xgb": [], "cnn": []}
meta = {"xgb": [], "cnn": []}
for seed in SEEDS:
    v, nit, pall, bst = train_xgb(seed)
    P["xgb"].append(pall); meta["xgb"].append({"seed": seed, "val_auc": v, "trees": nit})
    bst.save_model("m.ubj")
    api.upload_file(path_or_fileobj="m.ubj", path_in_repo=f"exp44/{bio}_xgb_k6_s{seed}.ubj",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp44 {bio} xgb_k6 s{seed}")
    print(f"xgb s{seed}: val {v:.4f} trees {nit} ({time.time()-t0:.0f}s)", flush=True)
for seed in SEEDS:
    v, state, pall = train_cnn(seed)
    P["cnn"].append(pall); meta["cnn"].append({"seed": seed, "val_auc": v})
    save_file({k: v2.contiguous() for k, v2 in state.items()}, "model.safetensors")
    api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"exp44/{bio}_shallow_cnn_s{seed}.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp44 {bio} shallow_cnn s{seed}")
    print(f"cnn s{seed}: val {v:.4f} ({time.time()-t0:.0f}s)", flush=True)

P = {f: np.mean(P[f], axis=0) for f in P}  # ensemble over seeds
yte = Y[te]
MK = matched_mask(gc[te], oe[te], yte)
chr_out = {}
for f in ("xgb", "cnn"):
    chr_out[f] = {"full_auc": fast_auc(yte, P[f][te]), "matched_auc": fast_auc(yte[MK], P[f][te][MK])}
print("chromosome ensembles:", {f: round(v["full_auc"], 4) for f, v in chr_out.items()}, flush=True)

# ---- re-assignments and gaps ----
draws = []
for tau in TAUS:
    for dseed in DRAW_SEEDS:
        ta = time.time()
        spl, cost = stratified_assign(CL[tau], dseed)
        rec = {"tau": tau, "draw_seed": dseed, "cost_J": cost,
               "split_sizes": {s: int((spl == i).sum()) for s, i in (("train", 0), ("val", 1), ("test", 2))},
               "pos_rates": {s: float(Y[spl == i].mean()) for s, i in (("train", 0), ("val", 1), ("test", 2))}}
        rec["tolerance_met"] = all(abs(rec["pos_rates"][s] - 0.5) <= 0.005 and
                                  abs(rec["split_sizes"][s] - t) <= 0.02 * t
                                  for s, t in (("train", tr.sum()), ("val", va.sum()), ("test", te.sum())))
        s_te = spl == 2
        y_s, cl_s = Y[s_te], CL[tau][s_te]
        m_s = matched_mask(gc[s_te], oe[s_te], y_s)
        for f in ("xgb", "cnn"):
            gap = chr_out[f]["full_auc"] - fast_auc(y_s, P[f][s_te])
            lo, hi = cluster_bootstrap_gap(yte, P[f][te], CL[tau][te], y_s, P[f][s_te], cl_s, seed=dseed)
            rec[f] = {"strat_full_auc": fast_auc(y_s, P[f][s_te]),
                      "gap": gap, "ci_lo": lo, "ci_hi": hi,
                      "ci_excludes_0": bool(lo > 0 or hi < 0),
                      "matched_gap": chr_out[f]["matched_auc"] - fast_auc(y_s[m_s], P[f][s_te][m_s])}
        draws.append(rec)
        print(f"tau {tau} draw {dseed}: J {cost:.2e} xgb gap {rec['xgb']['gap']:+.4f} "
              f"[{rec['xgb']['ci_lo']:+.4f},{rec['xgb']['ci_hi']:+.4f}] ({time.time()-ta:.0f}s)", flush=True)

r1 = {f: {"n_draws": len(draws), "n_ci_excludes_0": sum(dr[f]["ci_excludes_0"] and dr[f]["gap"] > 0 for dr in draws),
          "all_draws_positive_ci": all(dr[f]["ci_excludes_0"] and dr[f]["gap"] > 0 for dr in draws)}
      for f in ("xgb", "cnn")}
res = {"biosample": bio, "smoke": SMOKE,
       "protocol": {"taus": TAUS, "draw_seeds": DRAW_SEEDS, "ls_iters": LS_ITERS, "bootstrap": BOOT,
                    "seeds": SEEDS, "xgb_config": XGB_CONFIG[bio], "xgb_cap": XGB_CAP, "xgb_es": XGB_ES,
                    "cnn": {"lr": LR, "wd": WD, "max_epochs": EPOCHS, "patience": PATIENCE, "bs": BATCH,
                            "n_filters": NF, "kernel_width": KW},
                    "deviation": "plan asked tau 0.25; cluster assignments only provide 0.1/0.15/0.2/0.3/0.5 -> tau 0.30 used",
                    "design": "models trained once per biosample on the chromosome split and re-scored on each "
                              "stratified re-assignment (plan compute section); original run 31 retrained per split"},
       "chromosome": chr_out, "raw_models": meta, "draws": draws, "r1_per_biosample": r1}
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json",
                path_in_repo=("exp44_smoke_" if SMOKE else "exp44_") + f"{bio}_clusterredraws.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp44 {bio} cluster redraws")
print("DONE", flush=True)
