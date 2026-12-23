"""Experiment 53 (adversarial negative mining): do models trained on the hardest GC-matched
negatives become more or less composition-reliant?

Precommitted design and rules: docs/research/exp49_53_plans.md section 53.

Usage: python train.py BIOSAMPLE STAGE SEED [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878
  STAGE:     1 = train the standard models (ShallowCNN, tuned 6-mer XGBoost, CIM) on the
                benchmark training split, evaluate, upload models (stage 2 loads them);
             2 = load the stage-1 models of the same (biosample, seed), rescore the training
                negatives, re-sample negatives to the top-scoring 50% under the stage-1
                model ensemble (mean of the three models' probabilities) WITHIN each GC+CpG
                8x8 cell of the training negatives (same GC matching, cell-wise halving), and
                retrain the three models on all positives + the mined negatives with the same
                recipes (XGBoost reuses the stage-1 tuned configuration).
  SEED:      0 | 1 | 2          LIMIT: optional row cap (smoke only; never for the full run)

Stage-1 models: ShallowCNN (exp-42 recipe), tuned 6-mer XGBoost (grid-42 protocol, 24-trial
search, search rng 2301+seed), CIM (exp-39 full recipe: 128x19 filters, 64 JASPAR-seeded from
training rows, anchor loss 1.0, AdamW 3e-3, batch 256, <= 30 epochs, patience 5). Stage 2 keeps
the stage-1 JASPAR seed ids (identical feature dictionary) and the stage-1 XGB configuration.
Rules: R1 = matched AUROC rises vs stage 1 (paired window bootstrap B=2000 on the matched test
set, positive lower bound) in >= 2 of 3 biosamples (aggregate step) = hard negatives teach real
signal; H0 or a drop = the remaining margin is composition-anchored. R2 (reported): the
full-minus-matched gap change.
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar
(PxALabs/irg-jaspar2024), /input/cim (PxALabs/irg-cim-models; stage 2 only).
Outputs: result JSONs -> PxALabs/irg-cim-runs as {pfx}exp53_{bio}_stage{N}_seed{seed}.json;
models -> PxALabs/irg-cim-models under exp53/ as {pfx}{bio}_s{N}_{model}_seed{seed}[.safetensors|.ubj].
"""
import json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio, stage, seed_s = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
SEED = int(seed_s)
assert bio in ("tcell", "k562", "gm12878") and stage in ("1", "2") and SEED in (0, 1, 2)
assert LIMIT is None or LIMIT > 0
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
SPFX = f"exp53/{PFX}"
N_MOTIFS, WIDTH, N_SEEDED, RANK, EPOCHS_CIM, PATIENCE_CIM, BATCH = 128, 19, 64, 8, 30, 5, 256
NF, KW, EPOCHS_CNN, PATIENCE_CNN, LR_CNN, WD_CNN = 128, 15, 60, 8, 1e-3, 0.01
XTRIALS = 2 if SMOKE else 24
B_BOOT = 2000
if SMOKE:
    EPOCHS_CIM, PATIENCE_CIM, EPOCHS_CNN, PATIENCE_CNN = 3, 2, 3, 2

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy",
                    "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"],
                   capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
from scipy.stats import rankdata
import xgboost as xgb

api = HfApi(token=tokn)
T0 = time.time()
torch.manual_seed(SEED); np.random.seed(SEED)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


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
tr_idx, va_idx, te_idx = [np.where(m)[0] for m in (tr, va, te)]
print(bio, "stage", stage, "seed", SEED, "train", tr.sum(), "val", va.sum(), "test", te.sum(),
      "matched", MK.sum(), flush=True)

OH = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- JASPAR seeding (exp-39 recipe; ids stored in the meta for stage 2) ----------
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
assert len(motifs) > 100
fits = {k: v for k, v in motifs.items() if v.shape[0] <= WIDTH}


def pad_to_width(pwm):
    w = pwm.shape[0]
    if w == WIDTH: return pwm
    out = np.full((WIDTH, 4), 0.25, dtype=np.float32)
    off = (WIDTH - w) // 2
    out[off:off + w] = pwm
    return out


cand = {k: pad_to_width(v) for k, v in fits.items()}


def select_seed_ids(rows_idx):
    sub = rows_idx[np.random.default_rng(0).choice(len(rows_idx), size=min(1000, len(rows_idx)), replace=False)]
    xs = onehot(XI[sub])
    scoring = {}
    with torch.no_grad():
        for k, pwm in cand.items():
            w = torch.from_numpy(np.log(np.clip(pwm, 1e-4, None) / 0.25).T).float()
            s = F.conv1d(xs, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)
            scoring[k] = float(s.max(dim=2).values.mean())
    return sorted(scoring, key=scoring.get, reverse=True)[:N_SEEDED]


def seed_logodds_of(ids):
    return torch.from_numpy(np.stack([np.log(np.clip(cand[k], 1e-4, None) / 0.25).T for k in ids])).float()


class CIM(nn.Module):  # exp-39 full model
    def __init__(self, seed_logodds):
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
        return self.bias + z @ self.w + ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)


class ShallowCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, NF, KW, padding=KW // 2)
        self.fc = nn.Linear(NF, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return self.fc(h).squeeze(-1)


@torch.no_grad()
def predict_cnn(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


@torch.no_grad()
def predict_cim(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


def train_cnn(train_rows, ytrain):
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = ShallowCNN().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR_CNN, weight_decay=WD_CNN)
    tri = np.arange(len(train_rows))
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(SEED)
    for ep in range(EPOCHS_CNN):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = train_rows[tri[i:i + BATCH]]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(ytrain[tri[i:i + BATCH]]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict_cnn(model, va_idx)
        auc = fast_auc(Y[va_idx], pv)
        if auc > best:
            best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE_CNN: break
    model.load_state_dict(best_state)
    return model, best


def train_cim(train_rows, ytrain, seed_logodds):
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = CIM(seed_logodds).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    tri = np.arange(len(train_rows))
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(SEED)
    for ep in range(EPOCHS_CIM):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            sel = tri[i:i + BATCH]
            bi = train_rows[sel]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(ytrain[sel]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb) \
                + 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict_cim(model, va_idx)
        auc = fast_auc(Y[va_idx], pv)
        if auc > best:
            best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE_CIM: break
    model.load_state_dict(best_state)
    return model, best


def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


def eval_auroc(pte):
    return {"full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK])}


def boot_diff(p2, p1):
    """paired window bootstrap (B=2000) of matched-AUC(stage2) - matched-AUC(stage1)."""
    y, a, b = yte[MK], p1[MK], p2[MK]
    n = len(y)
    point = fast_auc(y, b) - fast_auc(y, a)
    brng = np.random.default_rng(0)
    diffs = []
    for _ in range(B_BOOT):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        diffs.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    diffs = np.array(diffs)
    return {"point": float(point), "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5))}


def local_or_hub(fname):
    p = f"/input/cim/{fname}"
    if os.path.exists(p):
        return p
    return hf_hub_download(MODELS_REPO, fname, repo_type="model", token=tokn)


KM = None  # k-mer features built lazily


def km_features(rows):
    global KM
    if KM is None:
        KM = kmer_features(XI)
    return KM[rows]


# ================= stage 1 =================
if stage == "1":
    seed_ids = select_seed_ids(tr_idx)
    seed_logodds = seed_logodds_of(seed_ids)
    print("seed motifs:", ", ".join(seed_ids[:8]), "...", flush=True)
    # CNN
    t0 = time.time()
    cnn, cnn_val = train_cnn(tr_idx, Y[tr_idx])
    pte_cnn = predict_cnn(cnn, te_idx)
    cnn_res = {"val_auc": cnn_val, **eval_auroc(pte_cnn), "seconds": round(time.time() - t0, 1)}
    print("cnn:", cnn_res, f"({time.time()-T0:.0f}s)", flush=True)
    # XGB (24-trial search, rng 2301+SEED)
    t0 = time.time()
    KMf = km_features(tr_idx)
    dtr = xgb.QuantileDMatrix(KMf, Y[tr_idx], max_bin=128)
    dva = xgb.QuantileDMatrix(km_features(va_idx), Y[va_idx], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(km_features(te_idx), ref=dtr, max_bin=128)
    srng = np.random.default_rng(2301 + SEED); best = (None, None, None, None)

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))

    for i in range(XTRIALS):
        c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
             "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
             "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
             "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
        if SMOKE:
            c["min_child_weight"] = 1.0  # smoke row counts are below the full-range values
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
             "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
        if np.isfinite(bst.best_score) and (best[0] is None or bst.best_score > best[0]):
            best = (float(bst.best_score), i, c, bst)
        print(f"  xgb trial {i}: val {bst.best_score:.4f} (best {best[1]}) ({time.time()-T0:.0f}s)", flush=True)
    assert best[3] is not None, "no xgb trial produced a finite validation score"
    xgb_model = best[3]
    pte_xgb = xgb_model.predict(dte, iteration_range=(0, int(xgb_model.best_iteration) + 1))
    xgb_res = {"val_auc": best[0], "trial": best[1], "config": best[2], **eval_auroc(pte_xgb),
               "seconds": round(time.time() - t0, 1)}
    print("xgb:", {k: v for k, v in xgb_res.items() if k != "config"}, f"({time.time()-T0:.0f}s)", flush=True)
    # CIM
    t0 = time.time()
    cim, cim_val = train_cim(tr_idx, Y[tr_idx], seed_logodds)
    pte_cim = predict_cim(cim, te_idx)
    cim_res = {"val_auc": cim_val, **eval_auroc(pte_cim), "seconds": round(time.time() - t0, 1)}
    print("cim:", cim_res, f"({time.time()-T0:.0f}s)", flush=True)
    # uploads: models + meta + result json
    tag = f"{SPFX}{bio}_s1"
    save_file({k: v.contiguous() for k, v in cnn.state_dict().items()}, "cnn.safetensors")
    api.upload_file(path_or_fileobj="cnn.safetensors", path_in_repo=f"{tag}_cnn_seed{SEED}.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp53 s1 {bio} cnn seed{SEED}")
    save_file({k: v.contiguous() for k, v in cim.state_dict().items()}, "cim.safetensors")
    api.upload_file(path_or_fileobj="cim.safetensors", path_in_repo=f"{tag}_cim_seed{SEED}.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp53 s1 {bio} cim seed{SEED}")
    xgb_model.save_model("xgb.ubj")
    api.upload_file(path_or_fileobj="xgb.ubj", path_in_repo=f"{tag}_xgb_seed{SEED}.ubj",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp53 s1 {bio} xgb seed{SEED}")
    jdump({"seed_jaspar_ids": seed_ids, "biosample": bio, "stage": 1, "seed": SEED,
           "n_motifs": N_MOTIFS, "width": WIDTH, "rank": RANK,
           "xgb_config": best[2], "xgb_best_iteration": int(xgb_model.best_iteration)},
          "meta.json")
    api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{tag}_meta_seed{SEED}.json",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp53 s1 {bio} meta seed{SEED}")
    res = {"exp": 53, "biosample": bio, "stage": 1, "seed": SEED, "smoke": SMOKE,
           "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
           "cnn": cnn_res, "xgb": xgb_res, "cim": cim_res,
           "gap_full_minus_matched": {m: r["full_auc"] - r["matched_auc"] for m, r in
                                      (("cnn", cnn_res), ("xgb", xgb_res), ("cim", cim_res))}}
    res["runtime_s"] = round(time.time() - T0, 1)
    jdump(res, "res.json")
    api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp53_{bio}_stage1_seed{SEED}.json",
                    repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp53 {bio} stage1 seed{SEED}")
    print(json.dumps(res, indent=1), flush=True)
    print("DONE", flush=True)
    sys.exit(0)

# ================= stage 2 =================
tag = f"{SPFX}{bio}_s1"
meta = json.load(open(local_or_hub(f"{tag}_meta_seed{SEED}.json")))
seed_ids = meta["seed_jaspar_ids"]
seed_logodds = seed_logodds_of(seed_ids)
xgb_cfg = meta["xgb_config"]
cnn = ShallowCNN().cuda(); cnn.load_state_dict(load_file(local_or_hub(f"{tag}_cnn_seed{SEED}.safetensors")))
cim = CIM(seed_logodds).cuda(); cim.load_state_dict(load_file(local_or_hub(f"{tag}_cim_seed{SEED}.safetensors")))
bst1 = xgb.Booster(); bst1.load_model(local_or_hub(f"{tag}_xgb_seed{SEED}.ubj"))
print("stage-1 models loaded", flush=True)
# stage-1 test predictions (recomputed from the models; identical to the stage-1 JSON)
pte1_cnn = predict_cnn(cnn, te_idx)
pte1_cim = predict_cim(cim, te_idx)
KMte = km_features(te_idx)
pte1_xgb = bst1.predict(xgb.QuantileDMatrix(KMte, max_bin=128))
s1 = {"cnn": eval_auroc(pte1_cnn), "xgb": eval_auroc(pte1_xgb), "cim": eval_auroc(pte1_cim)}
print("stage-1 test:", s1, flush=True)
# rescore train negatives under the stage-1 ensemble
tr_neg = tr_idx[Y[tr_idx] == 0]
p_neg_cnn = predict_cnn(cnn, tr_neg)
p_neg_cim = predict_cim(cim, tr_neg)
dtr_ref = xgb.QuantileDMatrix(km_features(tr_idx), Y[tr_idx], max_bin=128)
p_neg_xgb = bst1.predict(xgb.QuantileDMatrix(km_features(tr_neg), ref=dtr_ref, max_bin=128))
ens = (p_neg_cnn + p_neg_cim + p_neg_xgb) / 3.0
# mine: top-50% by ensemble score within each GC+CpG 8x8 cell of the train negatives
nb = 8
gb = np.digitize(gc[tr_neg], np.quantile(gc[tr_neg], np.linspace(0, 1, nb + 1)[1:-1]))
ob = np.digitize(oe[tr_neg], np.quantile(oe[tr_neg], np.linspace(0, 1, nb + 1)[1:-1]))
keep_neg = np.zeros(len(tr_neg), dtype=bool)
mined_per_cell = {}
for g in range(nb):
    for o in range(nb):
        cell = np.where((gb == g) & (ob == o))[0]
        if not len(cell):
            continue
        k = len(cell) // 2  # top-scoring 50% per cell (same GC matching: cell-wise halving)
        sel = cell[np.argsort(-ens[cell])[:k]]
        keep_neg[sel] = True
        mined_per_cell[f"{g}_{o}"] = {"n": int(len(cell)), "kept": int(k)}
mined_rows = tr_neg[keep_neg]
pos_rows = tr_idx[Y[tr_idx] == 1]
rows2 = np.concatenate([pos_rows, mined_rows])
y2 = np.concatenate([np.ones(len(pos_rows)), np.zeros(len(mined_rows))])
print(f"stage-2 training set: {len(pos_rows)} positives + {len(mined_rows)} mined negatives "
      f"(of {len(tr_neg)}; {keep_neg.mean():.1%} kept)", flush=True)
# retrain
t0 = time.time()
cnn2, cnn2_val = train_cnn(rows2, y2)
pte2_cnn = predict_cnn(cnn2, te_idx)
cnn2_res = {"val_auc": cnn2_val, **eval_auroc(pte2_cnn), "seconds": round(time.time() - t0, 1)}
print("cnn2:", cnn2_res, f"({time.time()-T0:.0f}s)", flush=True)
t0 = time.time()
KM2 = KM[rows2]
dtr2 = xgb.QuantileDMatrix(KM2, y2, max_bin=128)
dva2 = xgb.QuantileDMatrix(km_features(va_idx), Y[va_idx], ref=dtr2, max_bin=128)
dte2 = xgb.QuantileDMatrix(KMte, ref=dtr2, max_bin=128)
p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
     "seed": 2000 + SEED, "max_bin": 128, **xgb_cfg}
bst2 = xgb.train(p, dtr2, num_boost_round=1500, evals=[(dva2, "val")], early_stopping_rounds=40, verbose_eval=False)
pte2_xgb = bst2.predict(dte2, iteration_range=(0, int(bst2.best_iteration) + 1))
xgb2_res = {"val_auc": float(bst2.best_score), **eval_auroc(pte2_xgb), "seconds": round(time.time() - t0, 1),
            "config": xgb_cfg}
print("xgb2:", {k: v for k, v in xgb2_res.items() if k != "config"}, f"({time.time()-T0:.0f}s)", flush=True)
t0 = time.time()
cim2, cim2_val = train_cim(rows2, y2, seed_logodds)
pte2_cim = predict_cim(cim2, te_idx)
cim2_res = {"val_auc": cim2_val, **eval_auroc(pte2_cim), "seconds": round(time.time() - t0, 1)}
print("cim2:", cim2_res, f"({time.time()-T0:.0f}s)", flush=True)
# diffs + rule R1/R2
diffs = {"cnn": {"stage1": s1["cnn"], "stage2": eval_auroc(pte2_cnn), "boot_matched": boot_diff(pte2_cnn, pte1_cnn)},
         "xgb": {"stage1": s1["xgb"], "stage2": eval_auroc(pte2_xgb), "boot_matched": boot_diff(pte2_xgb, pte1_xgb)},
         "cim": {"stage1": s1["cim"], "stage2": eval_auroc(pte2_cim), "boot_matched": boot_diff(pte2_cim, pte1_cim)}}
for m in diffs:
    diffs[m]["matched_diff"] = diffs[m]["stage2"]["matched_auc"] - diffs[m]["stage1"]["matched_auc"]
    diffs[m]["gap_diff"] = ((diffs[m]["stage2"]["full_auc"] - diffs[m]["stage2"]["matched_auc"])
                            - (diffs[m]["stage1"]["full_auc"] - diffs[m]["stage1"]["matched_auc"]))
# uploads
tag2 = f"{SPFX}{bio}_s2"
save_file({k: v.contiguous() for k, v in cnn2.state_dict().items()}, "cnn2.safetensors")
api.upload_file(path_or_fileobj="cnn2.safetensors", path_in_repo=f"{tag2}_cnn_seed{SEED}.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp53 s2 {bio} cnn seed{SEED}")
save_file({k: v.contiguous() for k, v in cim2.state_dict().items()}, "cim2.safetensors")
api.upload_file(path_or_fileobj="cim2.safetensors", path_in_repo=f"{tag2}_cim_seed{SEED}.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp53 s2 {bio} cim seed{SEED}")
bst2.save_model("xgb2.ubj")
api.upload_file(path_or_fileobj="xgb2.ubj", path_in_repo=f"{tag2}_xgb_seed{SEED}.ubj",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp53 s2 {bio} xgb seed{SEED}")
res = {"exp": 53, "biosample": bio, "stage": 2, "seed": SEED, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum()),
             "stage2_train": int(len(rows2)), "stage2_pos": int(len(pos_rows)), "stage2_mined_neg": int(len(mined_rows)),
             "stage1_train_neg": int(len(tr_neg))},
       "mining": {"ensemble": "mean of stage-1 cnn/xgb/cim probabilities on train negatives",
                  "cells": mined_per_cell, "kept_frac": float(keep_neg.mean())},
       "models": diffs,
       "r1_rule": ("aggregate: matched AUROC rises vs stage 1 (bootstrap-positive) in >= 2 of 3 biosamples "
                   "= hard negatives teach real signal; H0 or a drop = the remaining margin is "
                   "composition-anchored"),
       "r2_note": "gap_diff = (full-minus-matched)_stage2 - (full-minus-matched)_stage1, per model"}
res["runtime_s"] = round(time.time() - T0, 1)
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp53_{bio}_stage2_seed{SEED}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp53 {bio} stage2 seed{SEED}")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
