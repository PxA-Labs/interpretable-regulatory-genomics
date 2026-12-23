"""Experiment 39 (CIM): train the composition-invariant motif-syntax model on one biosample.

Precommitted design and rules: docs/research/cim_model_plan.md. This script trains and reports;
the aggregate verdict (rules R1-R4) is applied by aggregate.py after all runs.

Usage: python train.py BIOSAMPLE VARIANT SEED [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878
  VARIANT:   full | nostd (no composition standardisation) | nopair (linear head only)   [R4 ablations]
  SEED:      0 | 1 | 2          LIMIT: optional row cap (smoke only; never for the full run)
Inputs are mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar (PxALabs/irg-jaspar2024).
Outputs: model safetensors + seed mapping -> PxALabs/irg-cim-models; result JSON -> PxALabs/irg-cim-runs.
The tuned 6-mer XGBoost baseline (probe.py protocol, 32 trials) is computed only for VARIANT=full SEED=0,
because the R1 paired bootstrap is precommitted on seed-0 predictions.
"""
import json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio, variant, seed_s = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
SEED = int(seed_s)
assert variant in ("full", "nostd", "nopair") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
N_MOTIFS, WIDTH, N_SEEDED, RANK, EPOCHS, PATIENCE, BATCH = 128, 19, 64, 8, 30, 5, 256

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "safetensors", "xgboost", "pyarrow", "scikit-learn", "scipy"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb

api = HfApi(token=tokn)
torch.manual_seed(SEED); np.random.seed(SEED)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data ----------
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


def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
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
print(bio, variant, "seed", SEED, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- JASPAR seeds (selection from training rows only) ----------
def parse_meme(path):
    motifs, cur, rows, width = {}, None, [], 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("MOTIF "):
                cur = line.split()[1]; rows = []
            elif line.startswith("letter-probability matrix"):
                width = int(line.split("w=")[1].split()[0])
            elif cur and line.strip() and not line.startswith("MOTIF") and not line.startswith("letter"):
                parts = line.split()
                if len(parts) == 4:
                    try: rows.append([float(x) for x in parts])
                    except ValueError: pass
                    if len(rows) == width:
                        motifs[cur] = np.array(rows, dtype=np.float32); cur = None
    return motifs


motifs = parse_meme("/input/jaspar/jaspar2024_core_vert_nr.meme")
assert len(motifs) > 100, f"MEME parse failed: {len(motifs)} motifs"
fits = {k: v for k, v in motifs.items() if v.shape[0] <= WIDTH}
print(f"JASPAR motifs: {len(motifs)} total, {len(fits)} with width <= {WIDTH}", flush=True)


def pad_to_width(pwm):  # pad with uniform 0.25 columns -> log-odds 0 (neutral)
    w = pwm.shape[0]
    if w == WIDTH: return pwm
    out = np.full((WIDTH, 4), 0.25, dtype=np.float32)
    off = (WIDTH - w) // 2
    out[off:off + w] = pwm
    return out


cand = {k: pad_to_width(v) for k, v in fits.items()}
sub = np.random.default_rng(0).choice(np.where(tr)[0], size=min(1000, tr.sum()), replace=False)
Xsub = torch.from_numpy(XI[sub]).long()
OH = torch.eye(5)  # ACGT one-hot lookup; index 4 (N) -> all-zero channel vector after slicing


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()  # (B, L)
    oh = OH[t][:, :, :4].permute(0, 2, 1)  # (B, 4, L); N positions become all-zero columns
    return oh.float()


scoring = {}
with torch.no_grad():
    xs = onehot(XI[sub])
    for k, pwm in cand.items():
        w = torch.from_numpy(np.log(np.clip(pwm, 1e-4, None) / 0.25).T).float()  # (4, W)
        s = F.conv1d(xs, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)  # correlation
        scoring[k] = float(s.max(dim=2).values.mean())
top = sorted(scoring, key=scoring.get, reverse=True)[:N_SEEDED]
seed_ids = top
seed_logodds = torch.from_numpy(np.stack([np.log(np.clip(cand[k], 1e-4, None) / 0.25).T for k in top])).float()  # (S, 4, W)
print("seed motifs:", ", ".join(top[:8]), "...", flush=True)


# ---------- model (kept in sync with src/models/motif_syntax.py) ----------
def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class CIM(nn.Module):
    def __init__(self):
        super().__init__()
        self.motif = nn.Conv1d(4, N_MOTIFS, WIDTH, bias=True)
        with torch.no_grad():
            init = torch.zeros(N_MOTIFS, 4, WIDTH)
            init[:N_SEEDED] = seed_logodds
            self.motif.weight.copy_(init); self.motif.bias.zero_()
            sd = max(seed_logodds.std().item(), 0.05)
            fr = self.motif.weight.data[N_SEEDED:]
            fr *= sd / fr.std(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        self.register_buffer("seed_anchor", seed_logodds.clone())
        self.rank = 0 if variant == "nopair" else RANK
        self.w = nn.Parameter(torch.zeros(N_MOTIFS))
        self.a = nn.Parameter(torch.zeros(max(self.rank, 1), N_MOTIFS) * 0.01)
        self.bv = nn.Parameter(torch.zeros(max(self.rank, 1), N_MOTIFS) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    def features(self, x):
        s = self.motif(x)
        s_rc = self.motif(rc(x)).flip(dims=[2])
        s = torch.maximum(s, s_rc)
        if variant == "nostd":  # R4 ablation: raw max scores, no standardisation
            return s.max(dim=2).values
        mx = s.max(dim=2).values
        return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)

    def forward(self, x):
        z = self.features(x)
        lin = z @ self.w
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1) if self.rank else 0.0
        return self.bias + lin + pair


model = CIM().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
tr_idx = np.where(tr)[0]; va_idx = np.where(va)[0]


def anchor_loss():
    return 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()


@torch.no_grad()
def predict(idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        p1 = torch.sigmoid(model(xb)); p2 = torch.sigmoid(model(rc(xb)))
        out.append(0.5 * (p1 + p2).cpu())
    model.train(); return torch.cat(out).numpy()


best_val, best_state, patience = -1, None, 0
t0 = time.time()
rng = np.random.default_rng(SEED)
for ep in range(EPOCHS):
    rng.shuffle(tr_idx)
    for i in range(0, len(tr_idx), BATCH):
        bi = tr_idx[i:i + BATCH]
        xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
        flip = torch.rand(len(bi), device="cuda") < 0.5
        xb[flip] = rc(xb[flip])
        loss = F.binary_cross_entropy_with_logits(model(xb), yb) + anchor_loss()
        opt.zero_grad(); loss.backward(); opt.step()
    pv = predict(va_idx)
    vauc = fast_auc(Y[va_idx], pv)
    print(f"epoch {ep}: val AUC {vauc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if vauc > best_val:
        best_val, patience = vauc, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience += 1
        if patience >= PATIENCE: break
model.load_state_dict(best_state)

pte = predict(np.where(te)[0])
res = {"biosample": bio, "variant": variant, "seed": SEED, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "val_auc": best_val, "full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK])}
res["invariance_gap_full_minus_matched"] = res["full_auc"] - res["matched_auc"]  # rule R2: <= 0.03

with torch.no_grad():  # rule R3: seeded filters vs their JASPAR seeds
    W = model.motif.weight[:N_SEEDED].cpu().flatten(1)
    S = seed_logodds.flatten(1)
    cos = F.cosine_similarity(W, S).numpy()
    pear = [float(np.corrcoef(W[i].numpy(), S[i].numpy())[0, 1]) for i in range(N_SEEDED)]
res["seed_filter_cosine_median"] = float(np.median(cos))
res["seed_filter_pearson_median"] = float(np.median(pear))

# rule R3 (reporting): top contributing motifs on the matched test set
with torch.no_grad():
    zt = []
    for i in range(0, MK.sum(), 2048):
        idx = np.where(MK)[0][i:i + 2048]
        zt.append(model.features(onehot(XI[idx]).cuda()).cpu())
    zt = torch.cat(zt)
    contrib = (zt * model.w.cpu()).mean(dim=0).numpy()
order = np.argsort(-np.abs(contrib))[:20]
res["top_motifs"] = [{"index": int(i), "jaspar": seed_ids[i] if i < N_SEEDED else None,
                      "mean_contribution": float(contrib[i])} for i in order]

# ---------- R1 baseline: tuned 6-mer XGBoost, only full/seed-0 (precommitted bootstrap basis) ----------
if variant == "full" and SEED == 0:
    def kmer_features(Xe, k=6):
        Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
        for r in range(len(Xe)):
            a = Xe[r].astype(np.int64); n = len(a) - k + 1
            idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
            for j in range(k):
                seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
            c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
            Xf[r] = c / max(c.sum(), 1)
        return Xf

    KM = kmer_features(XI)
    NT, XCAP, XES = 4 if SMOKE else 32, 1500, 40
    dtr = xgb.QuantileDMatrix(KM[tr], Y[tr], max_bin=128)
    dva = xgb.QuantileDMatrix(KM[va], Y[va], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(KM[te], ref=dtr, max_bin=128)
    srng = np.random.default_rng(2301); best = (-1, None, None); tb = time.time()

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
    for i in range(NT):
        c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
             "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
             "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
             "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        if bst.best_score > best[0]:
            best = (float(bst.best_score), i, bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)))
    print(f"xgb baseline: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-tb:.0f}s", flush=True)
    px = best[2]
    res["xgb6_baseline"] = {"val_auc": best[0], "full_auc": fast_auc(yte, px), "matched_auc": fast_auc(yte[MK], px[MK])}
    # R1 paired window bootstrap on the matched test set (B=2000, seed 0)
    y, a, b = yte[MK], px[MK], pte[MK]
    brng = np.random.default_rng(0); n = len(y); gaps = []
    for _ in range(2000):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        gaps.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    gaps = np.array(gaps)
    res["r1_cim_minus_xgb6_matched"] = {"point": float(fast_auc(y, b) - fast_auc(y, a)),
                                        "lo": float(np.percentile(gaps, 2.5)), "hi": float(np.percentile(gaps, 97.5))}

# ---------- upload ----------
tag = f"{bio}_{variant}_seed{SEED}" + ("_smoke" if SMOKE else "")
save_file({k: v.contiguous() for k, v in best_state.items()}, "model.safetensors")
api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"{tag}.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"CIM {tag}")
jdump({"seed_jaspar_ids": seed_ids, "biosample": bio, "variant": variant, "seed": SEED,
       "n_motifs": N_MOTIFS, "width": WIDTH, "rank": 0 if variant == "nopair" else RANK}, "meta.json")
api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{tag}_meta.json",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"CIM {tag} meta")
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{tag}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"CIM {tag} results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
