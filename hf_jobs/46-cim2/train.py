"""Experiment 46 (CIM-2): CIM with shuffle-null composition standardisation, one biosample.

Precommitted design and rules: docs/research/exp46_48_plans.md section 46 (extends
docs/research/cim_model_plan.md, experiment 39). This script trains and reports; the
aggregate verdict (rules R1-R3) is applied after all runs.

Usage: python train.py BIOSAMPLE VARIANT SEED [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878
  VARIANT:   full (K = 8 shuffles) | k4 (K = 4, the ablation)
  SEED:      0 | 1 | 2          LIMIT: optional row cap (smoke only; never for the full run)

CIM-2 = CIM (exp 39) with features z_m = (max s_m - mean_k max s_m^{shuf_k}) / (std_k + eps),
K dinucleotide-preserving shuffles of the SAME sequence (a real composition null). The
shuffles are generated on GPU by an edge-swap Markov chain whose accepted swaps preserve the
overlapping-dinucleotide counts of the sequence EXACTLY (hence GC and CpG o/e exactly); swap
positions are internal ([1, L-2]), so the first and last base stay fixed. 12000 iterations x
8 candidate pairs reaches chance-level positional decorrelation on 1 kb windows. The shuffle
null is a property of the sequence, not of the model seed: it is generated once per (biosample,
row set) with a fixed rng and cached on the job disk (reused by chained invocations).

Protocol identical to exp 39: seeds/arms/eval, AdamW lr 3e-3 wd 1e-4, batch 256, <= 30 epochs,
early stopping patience 5 on validation AUROC, RC-flip augmentation (exactly a no-op here: the
shuffle-null features are exactly reverse-complement invariant), seed-anchor penalty 1.0.
R1 (only VARIANT=full SEED=0): tuned 6-mer XGBoost (32-trial validation search) + paired window
bootstrap (B=2000, seed 0) on the GC+CpG 8x8 matched test set.
R2 (only VARIANT=full SEED=0): the exp-39 CIM checkpoint {bio}_full_seed0.safetensors
(PxALabs/irg-cim-models) is re-scored on the same test set and the paired bootstrap of
(gap_CIM - gap_CIM2) is reported (gap = full-minus-matched AUROC).
R3: seeded-filter Pearson/cosine vs JASPAR seeds + top contributing motifs, as exp 39.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar (PxALabs/irg-jaspar2024).
The exp-39 checkpoint is downloaded with hf_hub_download (needs HF_TOKEN).
Outputs: model safetensors + meta -> PxALabs/irg-cim-models as {bio}_cim2_{variant}_seed{n};
result JSON -> PxALabs/irg-cim-runs as [{pfx}]{bio}_cim2_{variant}_seed{n}.json.
"""
import hashlib, json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio, variant, seed_s = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
SEED = int(seed_s)
assert variant in ("full", "k4") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
K_SHUF = 8 if variant == "full" else 4
N_MOTIFS, WIDTH, N_SEEDED, RANK, EPOCHS, PATIENCE, BATCH = 128, 19, 64, 8, 30, 5, 256
SHUF_SEED, SHUF_ITERS, SHUF_ATTEMPTS, SHUF_CHUNK = 1234, 12000, 8, 4

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "safetensors", "xgboost", "pyarrow", "scikit-learn", "scipy"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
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


# ---------- JASPAR seeds (selection from training rows only; verbatim from exp 39) ----------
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


# ---------- GPU dinucleotide shuffles (edge-swap chain; exact dinucleotide preservation) ----------
@torch.no_grad()
def dinuc_shuffle(Xnp, nshuf, iters, attempts, seed, device="cuda", block=8192):
    """Xnp: (N, L) uint8 numpy -> (N, nshuf, L) uint8 tensor on device. See module docstring."""
    Xt = torch.from_numpy(Xnp)
    N, L = Xt.shape
    out = torch.empty((N, nshuf, L), dtype=torch.uint8)
    g = torch.Generator(device=device); g.manual_seed(seed)
    for b0 in range(0, N, block):
        s = Xt[b0:b0 + block].to(device)
        B = s.shape[0]
        t = s.unsqueeze(1).expand(B, nshuf, L).contiguous().view(B * nshuf, L)
        rows = torch.arange(B * nshuf, device=device)
        for _ in range(iters):
            i = torch.randint(1, L - 1, (B * nshuf, attempts), device=device, generator=g)
            j = torch.randint(1, L - 1, (B * nshuf, attempts), device=device, generator=g)
            si, sj = t.gather(1, i), t.gather(1, j)
            sim1, sip1 = t.gather(1, i - 1), t.gather(1, i + 1)
            sjm1, sjp1 = t.gather(1, j - 1), t.gather(1, j + 1)
            d = torch.stack([5 * sim1 + si, 5 * si + sip1, 5 * sjm1 + sj, 5 * sj + sjp1], 2)
            e = torch.stack([5 * sim1 + sj, 5 * sj + sip1, 5 * sjm1 + si, 5 * si + sjp1], 2)
            d, _ = d.sort(2); e, _ = e.sort(2)
            acc = ((j - i).abs() >= 2) & (si != sj) & (d == e).all(2)
            any_acc = acc.any(1)
            if any_acc.any():
                first = acc.long().argmax(1)  # first accepted candidate per chain
                ar = rows[any_acc]; f = first[any_acc]
                t[ar, i[ar, f]] = sj[ar, f]
                t[ar, j[ar, f]] = si[ar, f]
        out[b0:b0 + block] = t.view(B, nshuf, L).cpu()
    return out.to(device)


def load_or_make_shuffles():
    """K=8 shuffles for every row, fixed rng (not model-seed dependent), cached on /tmp."""
    h = hashlib.sha256("".join(d.id.astype(str).tolist()).encode()).hexdigest()[:8]
    cache = f"/tmp/shuf_cache_{bio}_{len(d)}rows_{h}.npy"
    t0 = time.time()
    if os.path.exists(cache):
        SH8 = torch.from_numpy(np.load(cache)).cuda()
        src = "cache"
    else:
        SH8 = dinuc_shuffle(XI, 8, SHUF_ITERS, SHUF_ATTEMPTS, SHUF_SEED)
        np.save(cache, SH8.cpu().numpy())
        src = "generated"
    print(f"shuffles [{src}]: {tuple(SH8.shape)} in {time.time()-t0:.0f}s", flush=True)
    assert SH8.shape == (len(d), 8, XI.shape[1])
    return SH8[:, :K_SHUF].contiguous()


SH = load_or_make_shuffles()  # (N, K, L) uint8 on cuda; same null for every variant/seed of this row set


def shuf_batch(bi):
    return SH[torch.from_numpy(np.asarray(bi)).long().to(SH.device)]


OHC = torch.eye(5).cuda()


def onehot_cuda(t):  # t: (..., L) uint8/int64 on cuda -> (..., 4, L) float
    return OHC[t.long()][..., :4].permute(*range(t.dim() - 1), -1, t.dim() - 1)


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- model: CIM-2 (kept in sync with src/models/motif_syntax.py) ----------
class CIM2(nn.Module):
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
        self.w = nn.Parameter(torch.zeros(N_MOTIFS))
        self.a = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
        self.bv = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    def scores(self, x):
        s = self.motif(x)
        s_rc = self.motif(rc(x)).flip(dims=[2])
        return torch.maximum(s, s_rc)

    def features(self, x, shuf_idx):
        """x: (B, 4, L) one-hot; shuf_idx: (B, K, L) uint8 -> z: (B, M)."""
        mx = self.scores(x).max(dim=2).values  # (B, M)
        B, K = shuf_idx.shape[0], shuf_idx.shape[1]
        nulls = []
        for c0 in range(0, K, SHUF_CHUNK):  # conv over shuffles in chunks (peak-memory control)
            sk = onehot_cuda(shuf_idx[:, c0:c0 + SHUF_CHUNK])            # (B, k, 4, L)
            sk = sk.reshape(B * sk.shape[1], 4, -1)                       # b-major flatten
            nulls.append(self.scores(sk).max(dim=2).values.view(B, -1, N_MOTIFS))  # (B, k, M)
        nulls = torch.cat(nulls, dim=1).permute(1, 0, 2)                  # (K, B, M)
        return (mx - nulls.mean(dim=0)) / (nulls.std(dim=0) + 1e-6)

    def forward(self, x, shuf_idx):
        z = self.features(x, shuf_idx)
        lin = z @ self.w
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)
        return self.bias + lin + pair


model = CIM2().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
tr_idx = np.where(tr)[0]; va_idx = np.where(va)[0]


def anchor_loss():
    return 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()


@torch.no_grad()
def predict(idx_np, bs=512):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        bi = idx_np[i:i + bs]
        xb = onehot(XI[bi]).cuda()
        sb = shuf_batch(bi)
        p1 = torch.sigmoid(model(xb, sb)); p2 = torch.sigmoid(model(rc(xb), sb))  # exact RC invariance -> p1 == p2
        out.append((0.5 * (p1 + p2)).cpu())
    model.train(); return torch.cat(out).numpy()


best_val, best_state, patience = -1, None, 0
t0 = time.time()
rng = np.random.default_rng(SEED)
for ep in range(EPOCHS):
    rng.shuffle(tr_idx)
    for i in range(0, len(tr_idx), BATCH):
        bi = tr_idx[i:i + BATCH]
        xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
        sb = shuf_batch(bi)
        flip = torch.rand(len(bi), device="cuda") < 0.5  # no-op for these features (exact RC invariance); kept for protocol fidelity
        xb[flip] = rc(xb[flip])
        loss = F.binary_cross_entropy_with_logits(model(xb, sb), yb) + anchor_loss()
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
res = {"exp": 46, "biosample": bio, "variant": variant, "k_shuffles": K_SHUF, "seed": SEED, "smoke": SMOKE,
       "shuffle": {"algorithm": "gpu edge-swap chain, exact dinucleotide preservation, endpoints fixed",
                   "iters": SHUF_ITERS, "attempts_per_iter": SHUF_ATTEMPTS, "rng_seed": SHUF_SEED,
                   "null_fixed_per_rowset": True},
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "val_auc": best_val, "full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK])}
res["invariance_gap_full_minus_matched"] = res["full_auc"] - res["matched_auc"]  # rule R2: <= 0.03

with torch.no_grad():  # z sanity: degenerate nulls and scale on the matched test set
    zt, stds = [], []
    mi = np.where(MK)[0]
    for i in range(0, len(mi), 512):
        bi = mi[i:i + 512]
        xb = onehot(XI[bi]).cuda(); sb = shuf_batch(bi)
        mx = model.scores(xb).max(dim=2).values
        nulls = []
        for c0 in range(0, K_SHUF, SHUF_CHUNK):
            sk = onehot_cuda(sb[:, c0:c0 + SHUF_CHUNK])
            sk = sk.reshape(sb.shape[0] * sk.shape[1], 4, -1)
            nulls.append(model.scores(sk).max(dim=2).values.view(sb.shape[0], -1, N_MOTIFS))
        nulls = torch.cat(nulls, dim=1).permute(1, 0, 2)  # (K, B, M)
        zt.append(((mx - nulls.mean(0)) / (nulls.std(0) + 1e-6)).cpu())
        stds.append(nulls.std(0).median(dim=1).values.cpu())  # per-window median motif-null std
    zt, stds = torch.cat(zt), torch.cat(stds)
    res["z_stats"] = {"mean_abs_z": float(zt.abs().mean()),
                      "windows_null_std_below_1e_5_frac": float((stds < 1e-5).float().mean())}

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
        zt.append(model.features(onehot(XI[idx]).cuda(), shuf_batch(idx)).cpu())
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
    res["r1_cim2_minus_xgb6_matched"] = {"point": float(fast_auc(y, b) - fast_auc(y, a)),
                                         "lo": float(np.percentile(gaps, 2.5)), "hi": float(np.percentile(gaps, 97.5))}

    # ---------- R2: exp-39 CIM checkpoint re-scored; paired bootstrap of gap difference ----------
    class CIM39(nn.Module):  # exp-39 model (position-wise standardisation), for checkpoint loading
        def __init__(self):
            super().__init__()
            self.motif = nn.Conv1d(4, N_MOTIFS, WIDTH, bias=True)
            with torch.no_grad():
                init = torch.zeros(N_MOTIFS, 4, WIDTH)
                init[:N_SEEDED] = seed_logodds
                self.motif.weight.copy_(init); self.motif.bias.zero_()
            self.register_buffer("seed_anchor", seed_logodds.clone())
            self.w = nn.Parameter(torch.zeros(N_MOTIFS))
            self.a = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
            self.bv = nn.Parameter(torch.zeros(RANK, N_MOTIFS) * 0.01)
            self.bias = nn.Parameter(torch.zeros(1))

        def features(self, x):
            s = self.scores_(x)
            mx = s.max(dim=2).values
            return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)

        def scores_(self, x):
            s = self.motif(x)
            s_rc = self.motif(rc(x)).flip(dims=[2])
            return torch.maximum(s, s_rc)

        def forward(self, x):
            z = self.features(x)
            return self.bias + z @ self.w + ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)

    ck = hf_hub_download(MODELS_REPO, f"{bio}_full_seed0.safetensors", repo_type="model", token=tokn)
    m39 = CIM39().cuda()
    m39.load_state_dict(load_file(ck))  # strict: overwrites init incl. the seed_anchor buffer
    m39.eval()
    with torch.no_grad():
        p39 = []
        for i in range(0, te.sum(), 2048):
            idx = np.where(te)[0][i:i + 2048]
            xb = onehot(XI[idx]).cuda()
            p39.append(0.5 * (torch.sigmoid(m39(xb)) + torch.sigmoid(m39(rc(xb)))).cpu())
        p39 = torch.cat(p39).numpy()
    gap39 = float(fast_auc(yte, p39) - fast_auc(yte[MK], p39[MK]))
    # paired bootstrap of (gap_CIM - gap_CIM2) over resampled test windows
    brng = np.random.default_rng(0); nt = len(yte); diffs = []
    for _ in range(2000):
        ix = brng.integers(0, nt, nt); yy = yte[ix]
        if yy.min() == yy.max(): continue
        m = MK[ix]
        if m.sum() < 10 or yy[m].min() == yy[m].max() or yy[~m].min() == yy[~m].max(): continue
        g39 = fast_auc(yy, p39[ix]) - fast_auc(yy[m], p39[ix][m])
        g46 = fast_auc(yy, pte[ix]) - fast_auc(yy[m], pte[ix][m])
        diffs.append(g39 - g46)
    diffs = np.array(diffs)
    res["r2_vs_cim39_seed0"] = {"cim39_source": f"{MODELS_REPO}/{bio}_full_seed0.safetensors",
                               "cim39_full_auc": float(fast_auc(yte, p39)), "cim39_matched_auc": float(fast_auc(yte[MK], p39[MK])),
                               "cim39_gap": gap39, "cim2_gap": res["invariance_gap_full_minus_matched"],
                               "gap_diff_point": float(gap39 - res["invariance_gap_full_minus_matched"]),
                               "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5))}
    print("R2 vs CIM39:", json.dumps(res["r2_vs_cim39_seed0"]), flush=True)

# ---------- upload ----------
tag = f"{bio}_cim2_{variant}_seed{SEED}" + ("_smoke" if SMOKE else "")
save_file({k: v.contiguous() for k, v in best_state.items()}, "model.safetensors")
api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"{tag}.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"CIM2 {tag}")
jdump({"seed_jaspar_ids": seed_ids, "biosample": bio, "variant": variant, "seed": SEED,
       "n_motifs": N_MOTIFS, "width": WIDTH, "rank": RANK, "k_shuffles": K_SHUF,
       "model_class": "CIM2 (shuffle-null standardisation, exp 46)"}, "meta.json")
api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{tag}_meta.json",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"CIM2 {tag} meta")
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{tag}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"CIM2 {tag} results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
