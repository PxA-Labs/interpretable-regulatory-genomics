"""Experiment 64 (MIT-style mechanistic invariance): four probes on our own trained models.

Precommitted design and rules: docs/research/exp64_67_plans.md #64. This script scores and reports
per biosample; the aggregate R1 verdict (>= 2 of 3 biosamples) is applied offline after all runs.

Usage: python probe.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional per-split row cap (smoke only; never full)

Models (all three scored on the SAME mutated sequences):
  CIM        exp-39 {bio}_full_seed0.safetensors from PxALabs/irg-cim-models (loaded, not retrained)
  ShallowCNN {bio}_grid42_cnn_f128_seed0.safetensors if already on the Hub, else RETRAINED in-job
             with the grid-42 protocol (f128, lr 1e-3, wd 0.01, batch 256, <= 60 epochs, patience 8)
  tuned XGB  6-mer XGBoost, 32-trial validation search, re-trained in-job (exp-39 protocol, rng 2301)

Probes on the matched-background test windows (the GC+CpG 8x8 matched subset of the test split).
All masks/moves are seeded (rng 64) and identical across the three models; score movement is
mean |p_mut - p_orig| over probe windows:
  (a) AT titration: central tract of length L in {25,50,100,200} replaced by AT-rich ("AT"*) vs
      GC-rich ("GC"*); sens_at = max over L of mean |p_AT - p_GC| (pure composition, same position).
  (b) positional ablation: strongest CIM motif site per window (fully inside); a 19 bp segment is
      masked = replaced by a random PERMUTATION of itself (composition exactly preserved, order
      destroyed) at each of the 10 position-decile centres AND at the motif site's own centre;
      sens_posablate = mean |dp| at the exact motif-site mask. The decile profile and the
      non-motif-decile mean are reported as the positional contrast.
  (c) spacing perturbation: the two strongest non-overlapping CIM motif sites; the downstream 19 bp
      segment is block-moved by delta in {+-25, +-50, +-100, +-200} bp (a permutation of the window:
      composition exactly preserved, never crossing the fixed site); sens_spacing = max over delta.
  (d) strand orientation: the strongest motif segment replaced by its reverse complement
      (composition exactly preserved); sens_rc = mean |dp|.

Rule R1 (precommitted): a model passes if the positional/spacing/orientation probes move its score
by more than 3x the AT-titration sensitivity. The plan wording does not fix ALL-vs-ANY over the
three probes, so per-probe pass flags and BOTH aggregate readings are recorded (pass_all3 requires
all three probes > 3x sens_at; pass_any1 any one); the offline verdict applies the reading.
Extra (design sentence "compared against the models' own composition-decodability"): 5-fold CV AUC
of logistic regression on [GC, CpG o/e] predicting (model score > median) on the matched windows.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows). Model weights are pulled
from PxALabs/irg-cim-models with hf_hub_download.
Outputs: result JSON -> PxALabs/irg-cim-runs as mit64_{bio}[_smoke].json. Models are NOT uploaded
from here; the grid-42 files stay owned by exp 42.
"""
import json, os, subprocess, sys, time

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
api = HfApi(token=tokn)

# CIM architecture constants (exp-39 full variant; {bio}_full_seed0_meta.json)
N_MOTIFS, WIDTH, N_SEEDED, RANK = 128, 19, 64, 8
NF, KW = 128, 15              # ShallowCNN (grid-42 / template protocol)
BATCH, EPOCHS, PATIENCE, LR, WD = 256, 60, 8, 1e-3, 0.01
XGB_TRIALS = 4 if SMOKE else 32
AT_LEN = [25, 50, 100, 200]
DELTAS = [-200, -100, -50, -25, 25, 50, 100, 200]


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data (blocks copied verbatim from the templates) ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:  # cap per split, balanced
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])  # (N, L) uint8, 4=N


def cpg_oe(ss):
    out = np.zeros(len(ss), dtype=np.float32)
    for i, s in enumerate(ss):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)


def matched_mask(gcv, oev, y, nb=8, mseed=0):  # identical to probe.py / notebooks 05-07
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


MK = matched_mask(gc[te], oe[te], Y[te]); yte = Y[te]
mki = np.where(MK)[0]  # matched-background windows: the probe set
te_idx = np.where(te)[0]
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(np.ascontiguousarray(a)).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()  # (B, 4, L); N -> all-zero columns


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- models ----------
class ShallowCNN(nn.Module):  # verbatim from hf_jobs/42-learningcurves/train_grid.py
    def __init__(self, nf):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, KW, padding=KW // 2)
        self.fc = nn.Linear(nf, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return self.fc(h).squeeze(-1)


class CIM(nn.Module):  # exp-39 full variant; seed_anchor registered so a strict state load works
    def __init__(self):
        super().__init__()
        self.motif = nn.Conv1d(4, N_MOTIFS, WIDTH, bias=True)
        self.register_buffer("seed_anchor", torch.zeros(N_SEEDED, 4, WIDTH))
        self.w = nn.Parameter(torch.zeros(N_MOTIFS))
        self.a = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
        self.bv = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    def features(self, x):
        s = self.motif(x)
        s_rc = self.motif(rc(x)).flip(dims=[2])
        s = torch.maximum(s, s_rc)
        mx = s.max(dim=2).values
        return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)

    def forward(self, x):
        z = self.features(x)
        lin = z @ self.w
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)
        return self.bias + lin + pair


@torch.no_grad()
def predict_torch(model, idx_np, bs=2048):
    """Strand-symmetric probabilities (exp-39 / grid-42 predict convention)."""
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


def kmer_features(Xe, k=6):  # verbatim from the templates
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


# --- CIM: load the exp-39 seed-0 fleet model from the Hub ---
mpath = hf_hub_download(MODELS_REPO, f"{bio}_full_seed0.safetensors", token=tokn)
cim = CIM()
cim.load_state_dict(load_file(mpath), strict=True)
cim.cuda().eval()
meta = json.load(open(hf_hub_download(MODELS_REPO, f"{bio}_full_seed0_meta.json", token=tokn)))
assert meta["n_motifs"] == N_MOTIFS and meta["width"] == WIDTH and meta["rank"] == RANK, "CIM meta mismatch"
print("CIM loaded from Hub:", mpath, flush=True)

# --- ShallowCNN f128 seed 0: download from grid-42 if present, else retrain (grid-42 protocol) ---
cnn_source = "hub"
try:
    cpath = hf_hub_download(MODELS_REPO, f"{bio}_grid42_cnn_f128_seed0.safetensors", token=tokn)
    cnn = ShallowCNN(NF)
    cnn.load_state_dict(load_file(cpath), strict=True)
    cnn.cuda().eval()
    print("ShallowCNN loaded from Hub:", cpath, flush=True)
except Exception as e:
    print(f"grid-42 f128 seed-0 model not on the Hub ({repr(e)[:120]}); retraining in-job", flush=True)
    cnn_source = "retrained_in_job"
    torch.manual_seed(0); np.random.seed(0)
    cnn = ShallowCNN(NF).cuda()
    opt = torch.optim.AdamW(cnn.parameters(), lr=LR, weight_decay=WD)
    tri, vai = np.where(tr)[0], np.where(va)[0]
    ep_cap, pa_cap = (3, 2) if SMOKE else (EPOCHS, PATIENCE)
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ep in range(ep_cap):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(cnn(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict_torch(cnn, vai)
        auc = fast_auc(Y[vai], pv)
        if auc > best: best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in cnn.state_dict().items()}
        else:
            patience += 1
            if patience >= pa_cap: break
    cnn.load_state_dict(best_state); cnn.cuda().eval()
    print(f"ShallowCNN retrained: val AUC {best:.4f} ({time.time()-t0:.0f}s)", flush=True)

# --- tuned 6-mer XGBoost: re-train with the exp-39 protocol ---
KM = kmer_features(XI)
dtr = xgb.QuantileDMatrix(KM[tr], Y[tr], max_bin=128)
dva = xgb.QuantileDMatrix(KM[va], Y[va], ref=dtr, max_bin=128)
dte_ = xgb.QuantileDMatrix(KM[te], ref=dtr, max_bin=128)
srng = np.random.default_rng(2301); best = (-1, None, None); t0 = time.time()


def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))


for i in range(XGB_TRIALS):
    c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
         "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
         "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
         "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
    if bst.best_score > best[0]:
        best = (float(bst.best_score), i, bst)
pte_xgb = best[2].predict(dte_, iteration_range=(0, int(best[2].best_iteration) + 1))
print(f"xgb6: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True)

pte_cim = predict_torch(cim, te_idx)
pte_cnn = predict_torch(cnn, te_idx)
PRED = {"cim": pte_cim, "cnn": pte_cnn, "xgb6": pte_xgb}
model_meta = {
    "cim": {"source": "hub_exp39_full_seed0", "full_auc": fast_auc(yte, pte_cim), "matched_auc": fast_auc(yte[MK], pte_cim[MK])},
    "cnn": {"source": cnn_source, "nf": NF, "full_auc": fast_auc(yte, pte_cnn), "matched_auc": fast_auc(yte[MK], pte_cnn[MK])},
    "xgb6": {"source": "retrained_exp39_protocol", "val_auc": best[0], "trial": best[1],
             "full_auc": fast_auc(yte, pte_xgb), "matched_auc": fast_auc(yte[MK], pte_xgb[MK])},
}
print({k: round(v["matched_auc"], 4) for k, v in model_meta.items()}, flush=True)
del KM, dva, dte_


@torch.no_grad()
def score_variants(var_idx):
    """Score a (Nv, 1000) uint8 variant matrix with all three models; {model: probs (Nv,)}."""
    out = {}
    for mname, model in (("cim", cim), ("cnn", cnn)):
        model.eval(); ps = []
        for i in range(0, len(var_idx), 2048):
            xb = onehot(var_idx[i:i + 2048]).cuda()
            ps.append((0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb))))).cpu())
        out[mname] = torch.cat(ps).numpy()
    out["xgb6"] = best[2].predict(xgb.DMatrix(kmer_features(var_idx)),
                                  iteration_range=(0, int(best[2].best_iteration) + 1))
    return out


# ---------- probe machinery ----------
Widx = np.ascontiguousarray(XI[mki])  # (Nw, 1000) matched-background windows
Nw = len(mki)
p0 = score_variants(Widx)             # originals, all three models
LO, HI = WIDTH // 2, 1000 - WIDTH // 2 - 1   # motif-site output positions fully inside the window [9, 990]
rng = np.random.default_rng(64)


def with_segment(a, b, repl):
    """repl: (Nw, b-a) replacement for input slice [a,b) -> new (Nw, 1000) uint8 matrix."""
    return np.concatenate([Widx[:, :a], repl, Widx[:, b:]], axis=1)


def permute_mask(a, b):
    """Random permutation of each window's segment [a,b): composition exactly preserved."""
    out = np.empty((Nw, b - a), dtype=np.uint8)
    for i in range(Nw):
        out[i] = rng.permutation(Widx[i, a:b])
    return out


# strongest CIM motif sites (fully inside the window), from the CIM's own scan
site_pos = np.zeros(Nw, dtype=np.int64)
with torch.no_grad():
    for i in range(0, Nw, 2048):
        xb = onehot(Widx[i:i + 2048]).cuda()
        s = cim.motif(xb)
        s_rc = cim.motif(rc(xb)).flip(dims=[2])
        s = torch.maximum(s, s_rc)[:, :, LO:HI + 1]      # (B, M, P)
        gi = s.flatten(1).argmax(dim=1).cpu().numpy()
        site_pos[i:i + 2048] = gi % (HI - LO + 1) + LO
print("probe windows:", Nw, "| strongest-site position range:", int(site_pos.min()), int(site_pos.max()), flush=True)

# second-strongest non-overlapping site (|pos - site1| >= WIDTH in output positions)
pos2 = np.full(Nw, -1, dtype=np.int64)
with torch.no_grad():
    for i in range(0, Nw, 2048):
        xb = onehot(Widx[i:i + 2048]).cuda()
        s = cim.motif(xb)
        s_rc = cim.motif(rc(xb)).flip(dims=[2])
        s = torch.maximum(s, s_rc)[:, :, LO:HI + 1]
        ar = torch.arange(s.shape[2], device="cuda")
        excl = (ar.unsqueeze(0) - torch.from_numpy(site_pos[i:i + 2048] - LO).long().cuda().unsqueeze(1)).abs() >= WIDTH
        s2 = s.masked_fill(~excl.unsqueeze(1), float("-inf")).flatten(1)
        gi = s2.argmax(dim=1).cpu().numpy()
        p2 = gi % (HI - LO + 1) + LO
        ok = np.isfinite(s2.max(dim=1).values.cpu().numpy())
        pos2[i:i + 2048] = np.where(ok, p2, -1)
left = np.minimum(site_pos, np.where(pos2 >= 0, pos2, site_pos))
right = np.maximum(site_pos, np.where(pos2 >= 0, pos2, site_pos))
print("spacing-probe windows (two non-overlapping sites):", int((pos2 >= 0).sum()), flush=True)

RES = {"biosample": bio, "smoke": SMOKE, "n_probe_windows": int(Nw),
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "models": model_meta, "probes": {}}

# ---- (a) AT titration: central tract AT-rich vs GC-rich ----
t0 = time.time(); at_curve = {}
for L in AT_LEN:
    a, b = 500 - L // 2, 500 - L // 2 + L
    at_seq = LUT[np.frombuffer(("AT" * L)[:L].encode(), dtype=np.uint8)]
    gc_seq = LUT[np.frombuffer(("GC" * L)[:L].encode(), dtype=np.uint8)]
    pa = score_variants(with_segment(a, b, np.tile(at_seq, (Nw, 1))))
    pg = score_variants(with_segment(a, b, np.tile(gc_seq, (Nw, 1))))
    at_curve[str(L)] = {m: float(np.mean(np.abs(pa[m] - pg[m]))) for m in pa}
    print(f"AT titration L={L}: {{{', '.join(f'{m}: {v:.4f}' for m, v in at_curve[str(L)].items())}}} ({time.time()-t0:.0f}s)", flush=True)
RES["probes"]["at_titration"] = {"per_L_mean_absdp_at_vs_gc": at_curve,
                                 "sens_at": {m: max(at_curve[L][m] for L in at_curve) for m in model_meta}}

# ---- (b) positional ablation ----
t0 = time.time()
dec_profile, motif_dp, other_dp = {}, {}, {}
for m in model_meta:
    dec_profile[m] = []; motif_dp[m] = []; other_dp[m] = []
for k in range(10):  # mask at each position-decile centre
    c = 50 + 100 * k
    a, b = c - WIDTH // 2, c + WIDTH // 2 + 1
    pv = score_variants(with_segment(a, b, permute_mask(a, b)))
    for m in pv:
        dpm = np.abs(pv[m] - p0[m])
        dec_profile[m].append(float(np.mean(dpm)))
        own = (site_pos // 100 == k)  # the motif's own decile
        motif_dp[m].append(dpm[own]); other_dp[m].append(dpm[~own])
    print(f"positional ablation decile {k} ({time.time()-t0:.0f}s)", flush=True)
# exact motif-site mask ("mask the motif-bearing segment")
a_all = np.clip(site_pos - WIDTH // 2, 0, 1000 - WIDTH)
repl = np.stack([rng.permutation(Widx[i, a_all[i]:a_all[i] + WIDTH]) for i in range(Nw)])
pv = score_variants(np.stack(
    [np.concatenate([Widx[i, :a_all[i]], repl[i], Widx[i, a_all[i] + WIDTH:]]) for i in range(Nw)]))
RES["probes"]["positional_ablation"] = {
    "decile_centres": [50 + 100 * k for k in range(10)],
    "mask": "random permutation of the masked 19bp segment (composition exactly preserved)",
    "decile_profile_mean_absdp": dec_profile,
    "motif_decile_mean_absdp": {m: float(np.mean(np.concatenate(motif_dp[m]))) for m in motif_dp},
    "other_decile_mean_absdp": {m: float(np.mean(np.concatenate(other_dp[m]))) for m in other_dp},
    "sens_posablate": {m: float(np.mean(np.abs(pv[m] - p0[m]))) for m in pv},
}
print("positional ablation sens:", RES["probes"]["positional_ablation"]["sens_posablate"], f"({time.time()-t0:.0f}s)", flush=True)

# ---- (c) spacing perturbation: block-move the downstream site ----
t0 = time.time(); sp_curve = {}; sp_n = {}
for dl in DELTAS:
    rows, mats = [], []
    for i in range(Nw):
        if pos2[i] < 0: continue
        p1, p2 = int(left[i]), int(right[i])
        tc = p2 + dl
        a, b = p2 - WIDTH // 2, p2 + WIDTH // 2 + 1
        if tc - WIDTH // 2 < 0 or tc + WIDTH // 2 + 1 > 1000: continue
        if tc - WIDTH // 2 < p1 + WIDTH // 2 + 1: continue  # must not touch the fixed segment
        s_ = Widx[i]; seg2 = s_[a:b]
        if dl > 0:
            new = np.concatenate([s_[:a], s_[b:tc + WIDTH // 2 + 1], seg2, s_[tc + WIDTH // 2 + 1:]])
        else:
            new = np.concatenate([s_[:tc - WIDTH // 2], seg2, s_[tc - WIDTH // 2:a], s_[b:]])
        assert len(new) == 1000
        rows.append(i); mats.append(new)
    if rows:
        pv = score_variants(np.stack(mats))
        sp_curve[str(dl)] = {m: float(np.mean(np.abs(pv[m] - p0[m][rows]))) for m in pv}
        sp_n[str(dl)] = len(rows)
        print(f"spacing delta {dl}: n={len(rows)} {{{', '.join(f'{m}: {sp_curve[str(dl)][m]:.4f}' for m in pv)}}} ({time.time()-t0:.0f}s)", flush=True)
    else:
        sp_n[str(dl)] = 0
        print(f"spacing delta {dl}: n=0", flush=True)
RES["probes"]["spacing"] = {"n_used": sp_n, "per_delta_mean_absdp": sp_curve,
                            "sens_spacing": {m: (max(sp_curve[dl][m] for dl in sp_curve) if sp_curve else 0.0) for m in model_meta}}

# ---- (d) strand orientation: reverse-complement the strongest motif segment ----
t0 = time.time()
RC_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
repl = np.stack([RC_LUT[Widx[i, a_all[i]:a_all[i] + WIDTH]][::-1] for i in range(Nw)])
pv = score_variants(np.stack(
    [np.concatenate([Widx[i, :a_all[i]], repl[i], Widx[i, a_all[i] + WIDTH:]]) for i in range(Nw)]))
RES["probes"]["strand_orientation"] = {"sens_rc": {m: float(np.mean(np.abs(pv[m] - p0[m]))) for m in pv}}
print("strand orientation sens:", RES["probes"]["strand_orientation"]["sens_rc"], f"({time.time()-t0:.0f}s)", flush=True)

# ---------- R1 bookkeeping (both aggregate readings; verdict applied offline) ----------
RES["r1"] = {}
for m in model_meta:
    sa = RES["probes"]["at_titration"]["sens_at"][m]
    sp = RES["probes"]["positional_ablation"]["sens_posablate"][m]
    sg = RES["probes"]["spacing"]["sens_spacing"][m]
    sr = RES["probes"]["strand_orientation"]["sens_rc"][m]
    RES["r1"][m] = {"sens_at": sa, "sens_posablate": sp, "sens_spacing": sg, "sens_rc": sr,
                    "ratio_posablate": sp / max(sa, 1e-9), "ratio_spacing": sg / max(sa, 1e-9),
                    "ratio_rc": sr / max(sa, 1e-9), "pass_posablate": bool(sp > 3 * sa),
                    "pass_spacing": bool(sg > 3 * sa), "pass_rc": bool(sr > 3 * sa),
                    "pass_all3": bool(sp > 3 * sa and sg > 3 * sa and sr > 3 * sa),
                    "pass_any1": bool(sp > 3 * sa or sg > 3 * sa or sr > 3 * sa)}

# ---------- composition decodability of the score (reported, no rule) ----------
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
comp = np.stack([gc[te][MK], oe[te][MK]], axis=1)
RES["composition_decodability"] = {}
for m in model_meta:
    sc = PRED[m][MK]
    lab = (sc > np.median(sc)).astype(int)
    if lab.min() == lab.max():
        RES["composition_decodability"][m] = None
        continue
    aucs = []
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(comp, lab):
        lr = LogisticRegression(max_iter=2000).fit(comp[trn], lab[trn])
        aucs.append(fast_auc(lab[tst], lr.predict_proba(comp[tst])[:, 1]))
    RES["composition_decodability"][m] = float(np.mean(aucs))

jdump(RES, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}mit64_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp64 MIT probes {bio}{' smoke' if SMOKE else ''}")
print(json.dumps(RES["r1"], indent=1), flush=True)
print("DONE", flush=True)
