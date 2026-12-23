"""Experiment 50 (adversarial composition challenge): how much GC can an adversary recover
from CIM's standardised z-features?

Precommitted design and rules: docs/research/exp49_53_plans.md section 50.

Usage: python train.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878   LIMIT: optional row cap (smoke only; never for the full run)

Design. Per biosample, three feature sets of 128 motif features each:
  cim    = exp-39 CIM (z-max per-sequence standardisation), checkpoint {bio}_full_seed0
  nostd  = exp-39 raw-max ablation, checkpoint {bio}_nostd_seed0
  cim2   = exp-46 CIM-2 (shuffle-null standardisation, K=8). If the exp-46 model
           {bio}_cim2_full_seed0.safetensors is already in PxALabs/irg-cim-models it is loaded;
           otherwise it is trained IN-JOB with the exp-46 recipe (GPU edge-swap dinucleotide
           shuffles, same protocol/seed as hf_jobs/46-cim2/train.py) and uploaded under the
           standard exp-46 name so exp 46 can reuse it (coordination note: exp 46 had not run
           when this script was written; only variant=full seed=0 is produced here).
Adversary = gradient-reversal head (GRL) on the 128 z-features: MLP 128->64->1 regressing the
window GC (z-scored on the train split). Phase A (probe): head alone trained on FROZEN features
(300 steps, Adam 1e-2) -> probe R^2 = GC recoverable from the trained features as-is. Phase B
(joint, DANN-style): backbone unfrozen, loss = BCE(classification) + lambda * MSE(gc), the
head attached through the GRL, lambda ramping linearly 0 -> 1 over the first 8 of <= 12 epochs
(batch 256, AdamW 3e-3 wd 1e-4 + anchor loss as in exp 39); model selection on validation
classification AUROC (patience 5). Report val/test R^2 of the adversary at the selected
checkpoint (primary) and at the final epoch (secondary), plus classification AUROCs
full/matched before and after.
Rule R1: pass if CIM-2's adversarial R^2 is below CIM's by a bootstrap-positive margin
(window bootstrap B=2000 on the test split) in >= 2 of 3 biosamples = round-2 standardisation
provably shrinks the composition channel. Fail = residual composition channel is irreducible
at the feature level. (The cross-biosample count is applied by the aggregate step.)
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar
(PxALabs/irg-jaspar2024), /input/cim (PxALabs/irg-cim-models).
Outputs: result JSON -> PxALabs/irg-cim-runs as {pfx}exp50_{bio}.json; in-job CIM-2 model + meta
-> PxALabs/irg-cim-models as {bio}_cim2_full_seed0[...] (only when trained in-job).
"""
import json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert bio in ("tcell", "k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
N_MOTIFS, WIDTH, N_SEEDED, RANK = 128, 19, 64, 8
K_SHUF, SHUF_SEED, SHUF_ITERS, SHUF_ATTEMPTS = 8, 1234, (300 if SMOKE else 12000), 8
EPOCHS_CIM2, PATIENCE_CIM2, BATCH = (3 if SMOKE else 30), (2 if SMOKE else 5), 256
PROBE_STEPS = 60 if SMOKE else 300
EPOCHS_ADV, PATIENCE_ADV, LAM_RAMP = (3 if SMOKE else 12), (2 if SMOKE else 5), 8
B_BOOT = 2000

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy",
                    "torch", "safetensors", "pyarrow", "scipy", "scikit-learn"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
from scipy.stats import rankdata

api = HfApi(token=tokn)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def r2_score(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


T0 = time.time()
torch.manual_seed(0); np.random.seed(0)

# ---------- data ----------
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
tr_idx, va_idx, te_idx = [np.where(m)[0] for m in (tr, va, te)]
gc_mu, gc_sd = float(gc[tr].mean()), float(gc[tr].std() + 1e-8)
GCZ = ((gc - gc_mu) / gc_sd).astype(np.float32)
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)

OH = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- JASPAR seeding (needed only for the in-job CIM-2 fallback) ----------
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
sub = np.random.default_rng(0).choice(tr_idx, size=min(1000, len(tr_idx)), replace=False)
scoring = {}
with torch.no_grad():
    xs = onehot(XI[sub])
    for k, pwm in cand.items():
        w = torch.from_numpy(np.log(np.clip(pwm, 1e-4, None) / 0.25).T).float()
        s = F.conv1d(xs, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)
        scoring[k] = float(s.max(dim=2).values.mean())
top = sorted(scoring, key=scoring.get, reverse=True)[:N_SEEDED]
seed_ids = top
seed_logodds = torch.from_numpy(np.stack(
    [np.log(np.clip(cand[k], 1e-4, None) / 0.25).T for k in top])).float()
print("seed motifs:", ", ".join(top[:8]), "...", flush=True)


# ---------- models ----------
class CIM39(nn.Module):  # exp-39 checkpoint class (full: z-max std; nostd: raw max)
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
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
        s = self.motif(x)
        s_rc = self.motif(rc(x)).flip(dims=[2])
        s = torch.maximum(s, s_rc)
        if self.variant == "nostd":
            return s.max(dim=2).values
        mx = s.max(dim=2).values
        return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)

    def forward(self, x):
        z = self.features(x)
        return self.bias + z @ self.w + ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)


class CIM2(nn.Module):  # exp-46 model (shuffle-null standardisation), verbatim protocol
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
        mx = self.scores(x).max(dim=2).values
        B, K = shuf_idx.shape[0], shuf_idx.shape[1]
        nulls = []
        for c0 in range(0, K, 4):
            sk = onehot_cuda(shuf_idx[:, c0:c0 + 4])
            sk = sk.reshape(B * sk.shape[1], 4, -1)
            nulls.append(self.scores(sk).max(dim=2).values.view(B, -1, N_MOTIFS))
        nulls = torch.cat(nulls, dim=1).permute(1, 0, 2)
        return (mx - nulls.mean(dim=0)) / (nulls.std(dim=0) + 1e-6)

    def forward(self, x, shuf_idx):
        z = self.features(x, shuf_idx)
        return self.bias + z @ self.w + ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)


@torch.no_grad()
def dinuc_shuffle(Xnp, nshuf, iters, attempts, seed, device="cuda", block=8192):
    """Exp-46 GPU edge-swap chain: exact overlapping-dinucleotide preservation, endpoints fixed."""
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
            dd = torch.stack([5 * sim1 + si, 5 * si + sip1, 5 * sjm1 + sj, 5 * sj + sjp1], 2)
            ee = torch.stack([5 * sim1 + sj, 5 * sj + sip1, 5 * sjm1 + si, 5 * si + sjp1], 2)
            dd, _ = dd.sort(2); ee, _ = ee.sort(2)
            acc = ((j - i).abs() >= 2) & (si != sj) & (dd == ee).all(2)
            any_acc = acc.any(1)
            if any_acc.any():
                first = acc.long().argmax(1)
                ar = rows[any_acc]; f = first[any_acc]
                t[ar, i[ar, f]] = sj[ar, f]
                t[ar, j[ar, f]] = si[ar, f]
        out[b0:b0 + block] = t.view(B, nshuf, L).cpu()
    return out.to(device)


OHC = torch.eye(5).cuda()


def onehot_cuda(t):  # (..., L) uint8 -> (..., 4, L) float
    return OHC[t.long()][..., :4].permute(*range(t.dim() - 1), -1, t.dim() - 1)


def anchor_loss_of(model):
    return 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()


def get_checkpoint(fname):
    p = f"/input/cim/{fname}"
    if os.path.exists(p):
        return p, "mount"
    try:
        return hf_hub_download(MODELS_REPO, fname, repo_type="model", token=tokn), "hub"
    except Exception as e:
        print(f"checkpoint {fname} not found ({type(e).__name__})", flush=True)
        return None, None


# ---------- CIM-2: load exp-46 model or train in-job (exp-46 recipe) ----------
cim2_file = f"{bio}_cim2_full_seed0.safetensors" if not SMOKE else f"{bio}_cim2_full_seed0_smoke.safetensors"
cim2_path, cim2_src = get_checkpoint(cim2_file)
CIM2_INJOB = None  # set by the in-job training branch below
SH = None
if cim2_path is None:
    print(f"CIM-2 checkpoint absent; training in-job (exp-46 recipe, K={K_SHUF})", flush=True)
    ts = time.time()
    SH = dinuc_shuffle(XI, K_SHUF, SHUF_ITERS, SHUF_ATTEMPTS, SHUF_SEED)
    # exactness check: overlapping-dinucleotide counts must be identical for every shuffle
    # (chunked over rows: the full one-hot of all shuffles is ~14 GB for the big biosamples)
    with torch.no_grad():
        ok, same, tot = [], 0, 0
        for c0 in range(0, len(XI), 1024):
            sl = slice(c0, c0 + 1024)
            xt_c = torch.from_numpy(XI[sl]).cuda().long()           # (R, L)
            xoh = OHC[xt_c][..., :4]                                 # (R, L, 4)
            orig = torch.einsum("blc,bld->bcd", xoh[:, :-1], xoh[:, 1:])
            shoh = OHC[SH[sl].long()][..., :4]                       # (R, K, L, 4)
            shd = torch.einsum("bklc,bkld->bkcd", shoh[:, :, :-1], shoh[:, :, 1:])
            ok.append((orig.unsqueeze(1) == shd).all(dim=(2, 3)).cpu())
            same += (SH[sl].long() == xt_c.unsqueeze(1)).sum().item()
            tot += SH[sl].numel()
        assert torch.cat(ok).all(), "dinucleotide preservation violated"
        same = same / tot
    print(f"shuffles exact-checked in {time.time()-ts:.0f}s; frac positions unchanged vs original {same:.3f}", flush=True)
    torch.manual_seed(0); np.random.seed(0)
    m2 = CIM2().cuda()
    opt = torch.optim.AdamW(m2.parameters(), lr=3e-3, weight_decay=1e-4)
    tri = tr_idx.copy(); best_val, best_state, patience = -1, None, 0
    rng = np.random.default_rng(0)
    for ep in range(EPOCHS_CIM2):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            sb = SH[torch.from_numpy(bi).long()]
            loss = F.binary_cross_entropy_with_logits(m2(xb, sb), yb) + anchor_loss_of(m2)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = []
        with torch.no_grad():
            m2.eval()
            for i in range(0, len(va_idx), 512):
                bi = va_idx[i:i + 512]
                xb = onehot(XI[bi]).cuda(); sb = SH[torch.from_numpy(bi).long()]
                pv.append(torch.sigmoid(m2(xb, sb)).cpu())
            m2.train()
        vauc = fast_auc(Y[va_idx], torch.cat(pv).numpy())
        print(f"CIM-2 epoch {ep}: val AUC {vauc:.4f} ({time.time()-T0:.0f}s)", flush=True)
        if vauc > best_val:
            best_val, patience, best_state = vauc, 0, {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE_CIM2: break
    m2.load_state_dict(best_state)
    CIM2_INJOB = m2  # wired into MODELS below, once the dict exists
    tag = f"{bio}_cim2_full_seed0" + ("_smoke" if SMOKE else "")
    save_file({k: v.contiguous() for k, v in best_state.items()}, "cim2.safetensors")
    api.upload_file(path_or_fileobj="cim2.safetensors", path_in_repo=f"{tag}.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp50 in-job CIM-2 {tag}")
    jdump({"seed_jaspar_ids": seed_ids, "biosample": bio, "variant": "full", "seed": 0,
           "n_motifs": N_MOTIFS, "width": WIDTH, "rank": RANK, "k_shuffles": K_SHUF,
           "model_class": "CIM2 (shuffle-null standardisation, exp 46 recipe; trained by exp 50)",
           "trained_by": "exp50-advgc (exp 46 had not run)"}, "meta.json")
    api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{tag}_meta.json",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp50 in-job CIM-2 {tag} meta")
    cim2_src = "trained_in_job"
else:
    print(f"CIM-2 checkpoint loaded via {cim2_src}", flush=True)


# ---------- feature extractors per variant ----------
def load_cim39(variant):
    fname = f"{bio}_{variant}_seed0.safetensors"
    p, src = get_checkpoint(fname)
    assert p is not None, f"missing exp-39 checkpoint {fname}"
    m = CIM39(variant).cuda()
    m.load_state_dict(load_file(p))
    return m


MODELS = {}
for variant in ("full", "nostd"):
    MODELS[variant] = load_cim39(variant)
if cim2_path is not None:
    pass  # loaded below (needs SH)
if SH is None:  # shuffles needed for cim2 features even when the model is loaded
    ts = time.time()
    SH = dinuc_shuffle(XI, K_SHUF, SHUF_ITERS, SHUF_ATTEMPTS, SHUF_SEED)
    print(f"shuffles generated in {time.time()-ts:.0f}s", flush=True)
if cim2_path is not None:
    m2 = CIM2().cuda()
    m2.load_state_dict(load_file(cim2_path))
    MODELS["cim2"] = m2
else:
    assert CIM2_INJOB is not None, "in-job CIM-2 missing"
    MODELS["cim2"] = CIM2_INJOB


def features_of(variant, idx_np, bs=1024):
    """Frozen z-features (N, 128) for a variant, and a batch-callable for training."""
    m = MODELS["full"] if variant == "full" else MODELS[variant]
    out = []
    with torch.no_grad():
        for i in range(0, len(idx_np), bs):
            bi = idx_np[i:i + bs]
            xb = onehot(XI[bi]).cuda()
            if variant == "cim2":
                out.append(m.features(xb, SH[torch.from_numpy(bi).long()]).cpu())
            else:
                out.append(m.features(xb).cpu())
    return torch.cat(out)


def auc_of(variant, idx_np, bs=2048):
    m = MODELS["full"] if variant == "full" else MODELS[variant]
    out = []
    with torch.no_grad():
        m.eval()
        for i in range(0, len(idx_np), bs):
            bi = idx_np[i:i + bs]
            xb = onehot(XI[bi]).cuda()
            if variant == "cim2":
                p = torch.sigmoid(m(xb, SH[torch.from_numpy(bi).long()]))
                out.append(p.cpu())
            else:
                p1 = torch.sigmoid(m(xb)); p2 = torch.sigmoid(m(rc(xb)))
                out.append((0.5 * (p1 + p2)).cpu())
        m.train()
    return torch.cat(out).numpy()


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


def grl(x, lam):
    return GRL.apply(x, lam)


class AdvHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_MOTIFS, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


def adversarial_phase(variant):
    """Probe (frozen features) + joint GRL training; returns (metrics, adv head test preds, probe head test preds)."""
    m = MODELS["full"] if variant == "full" else MODELS[variant]
    name = {"full": "cim", "nostd": "nostd", "cim2": "cim2"}[variant]
    res = {"variant": name}
    # classification AUROCs from the loaded checkpoint (before adversarial training)
    pv, pt = auc_of(variant, va_idx), auc_of(variant, te_idx)
    res["pre_val_auc"] = fast_auc(Y[va_idx], pv)
    res["pre_full_auc"] = fast_auc(yte, pt); res["pre_matched_auc"] = fast_auc(yte[MK], pt[MK])
    # frozen features + probe head (phase A)
    Ztr = features_of(variant, tr_idx)
    head = AdvHead().cuda()
    opt_h = torch.optim.Adam(head.parameters(), lr=1e-2)
    gcz = torch.from_numpy(GCZ).cuda()
    prng = np.random.default_rng(0)
    for st in range(PROBE_STEPS):
        bi = prng.choice(len(tr_idx), size=min(4096, len(tr_idx)), replace=False)
        zb = Ztr[bi].cuda(); yb = gcz[torch.from_numpy(bi).long()]
        loss = F.mse_loss(head(zb), yb)
        opt_h.zero_grad(); loss.backward(); opt_h.step()
    with torch.no_grad():
        head.eval()
        for split, idx in (("val", va_idx), ("test", te_idx)):
            z = features_of(variant, idx)
            p = head(z.cuda()).cpu().numpy() * gc_sd + gc_mu
            res[f"probe_r2_{split}"] = r2_score(gc[idx], p)
        zt_probe = features_of(variant, te_idx)
        pt_probe = head(zt_probe.cuda()).cpu().numpy() * gc_sd + gc_mu
        head.train()
    # joint GRL training (phase B): classification BCE + adversarial GC MSE through the GRL
    head = AdvHead().cuda()  # fresh head; the probe head only measured the frozen features
    params = [{"params": list(m.parameters()), "lr": 3e-3, "weight_decay": 1e-4},
              {"params": list(head.parameters()), "lr": 1e-2}]
    opt = torch.optim.AdamW(params)
    tri = tr_idx.copy()
    rng = np.random.default_rng(0)
    best_val, best_state, patience, final_state = -1, None, 0, None
    for ep in range(EPOCHS_ADV):
        lam = min(1.0, (ep + 1) / LAM_RAMP)
        rng.shuffle(tri)
        m.train(); head.train()
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            gb = torch.from_numpy(GCZ[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5  # RC-flip augmentation (no-op for cim2 features)
            if variant == "cim2":
                sb = SH[torch.from_numpy(bi).long()]
                z = m.features(xb, sb)  # RC-invariant features; flip would be a no-op (exp 46)
                logits = m.bias + z @ m.w + ((z @ m.a.T) * (z @ m.bv.T)).sum(dim=1)
            else:
                xb[flip] = rc(xb[flip])
                z = m.features(xb)
                logits = m(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb) \
                + F.mse_loss(head(grl(z, lam)), gb) + anchor_loss_of(m)
            opt.zero_grad(); loss.backward(); opt.step()
        pvv = fast_auc(Y[va_idx], auc_of(variant, va_idx))
        print(f"  {name} adv epoch {ep}: lam {lam:.2f} val AUC {pvv:.4f} ({time.time()-T0:.0f}s)", flush=True)
        final_state = ({k: v.detach().cpu().clone() for k, v in m.state_dict().items()},
                       {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        if pvv > best_val:
            best_val, patience = pvv, 0
            best_state = final_state
        else:
            patience += 1
            if patience >= PATIENCE_ADV: break

    def eval_state(state):
        ms, hs = state
        m.load_state_dict(ms); head.load_state_dict(hs)
        out, pt_head = {}, None
        with torch.no_grad():
            m.eval(); head.eval()
            for split, idx in (("val", va_idx), ("test", te_idx), ("matched", te_idx[MK])):
                z = features_of(variant, idx)
                p = head(z.cuda()).cpu().numpy() * gc_sd + gc_mu
                out[split] = r2_score(gc[idx], p)
            zt = features_of(variant, te_idx)
            pt_head = head(zt.cuda()).cpu().numpy() * gc_sd + gc_mu
            m.train()
        return out, pt_head

    res["adv_r2_bestval"], pt_head = eval_state(best_state)
    res["adv_r2_final"], _ = eval_state(final_state)
    # classification AUROCs after adversarial training (selected checkpoint = best val)
    m.load_state_dict(best_state[0])
    pt2 = auc_of(variant, te_idx)
    res["post_full_auc"] = fast_auc(yte, pt2); res["post_matched_auc"] = fast_auc(yte[MK], pt2[MK])
    res["post_val_auc"] = best_val
    return res, pt_head, pt_probe


res = {"exp": 50, "biosample": bio, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "protocol": {"adversary": "MLP 128-64-1 via GRL, GC z-scored on train",
                     "probe_steps": PROBE_STEPS, "adv_epochs": EPOCHS_ADV, "lam_ramp_epochs": LAM_RAMP,
                     "lam_max": 1.0, "batch": BATCH, "b_boot": B_BOOT},
       "cim2_source": cim2_src,
       "shuffle": {"algorithm": "gpu edge-swap chain (exp-46), exact dinucleotide preservation",
                   "iters": SHUF_ITERS, "k": K_SHUF, "seed": SHUF_SEED}}
heads, probes = {}, {}
for variant in ("full", "nostd", "cim2"):
    t0 = time.time()
    r, pt_head, pt_probe = adversarial_phase(variant)
    res[{"full": "cim", "nostd": "nostd", "cim2": "cim2"}[variant]] = r
    heads[{"full": "cim", "nostd": "nostd", "cim2": "cim2"}[variant]] = pt_head
    probes[{"full": "cim", "nostd": "nostd", "cim2": "cim2"}[variant]] = pt_probe
    print(f"{variant}: probe test R2 {r['probe_r2_test']:.3f} adv bestval test R2 "
          f"{r['adv_r2_bestval']['test']:.3f} ({time.time()-t0:.0f}s)", flush=True)

# ---------- R1: CIM-2's adversarial R^2 below CIM's, window bootstrap (B=2000) ----------
def boot_r2_diff(pred_a, pred_b, B=2000):
    """bootstrap CI of R2(gc, pred_a) - R2(gc, pred_b) over test windows."""
    y = gc[te_idx]
    n = len(y)
    point = r2_score(y, pred_a) - r2_score(y, pred_b)
    diffs = []
    brng = np.random.default_rng(0)
    for _ in range(B):
        ix = brng.integers(0, n, n)
        yy = y[ix]
        diffs.append(r2_score(yy, pred_a[ix]) - r2_score(yy, pred_b[ix]))
    diffs = np.array(diffs)
    return {"point": float(point), "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5))}


res["r1_cim_minus_cim2_adv_test"] = boot_r2_diff(heads["cim"], heads["cim2"])
res["r1_cim_minus_cim2_probe_test"] = boot_r2_diff(probes["cim"], probes["cim2"])
res["reported_cim_minus_nostd_adv_test"] = boot_r2_diff(heads["cim"], heads["nostd"])
res["r1_rule"] = ("pass if CIM-2's adversarial R^2 is below CIM's by a bootstrap-positive margin "
                  "in >= 2 of 3 biosamples (aggregate step); fail = residual composition channel "
                  "is irreducible at the feature level")
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp50_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp50 {bio} results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
