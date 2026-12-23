"""Experiment 62 (multi-biosample CIM): one CIM trained jointly on tcell + k562 + gm12878.

Precommitted design and rules: docs/research/exp54_63_plans.md section 62. This script trains one
seed and reports; the R1 verdict (>= 2 of 3 biosamples within 0.01) is read from the three result
JSONs offline (it compares against exp 39's per-biosample CIM results, downloaded in-job).

Usage: python train.py SEED [LIMIT]
  SEED: 0 | 1 | 2       LIMIT: optional per-split row cap per biosample (smoke only)

Model = exp 39's CIM (128 motifs of width 19, 64 JASPAR-seeded, rank-8 pair terms, composition
standardisation, seed-anchor L2) extended with the plan's cell-type terms: a learned per-biosample
bias (3 params) and per-biosample scaling of the linear motif terms, logit_b = bias[b] +
sum_m w_m * exp(g_{b,m}) * z_m + pair(z) with g initialised at 0 (scale 1). The pair terms are
shared across biosamples ("per-biosample scaling of motif terms" is applied to the named per-motif
linear terms, which is where R2's differential lives; documented interpretation). JASPAR seed
selection follows exp 39 (top 64 by mean max score) on a pooled sample of up to 334 training rows
per biosample (rng 0), so the seed set is shared by all three biosamples.

Training: pooled train rows of all three biosamples (each row carries its biosample index; loci may
repeat across biosamples - each (window, biosample) pair is its own training example), batch 256,
AdamW lr 3e-3 wd 1e-4, <= 30 epochs, early stopping patience 5 on the mean validation AUROC across
the three biosamples, rc-flip augmentation, seed-anchor weight 1.0. Evaluation: per-biosample
full and matched AUROC on each biosample's own GC x CpG 8x8 matched test set (the exp 39 protocol,
matched_mask mseed 0), against exp 39's {bio}_full_seed{SEED}.json (downloaded from
PxALabs/irg-cim-runs).

R2 (pre-specified case: SPI1 up in GM12878): the joint model's Spi1 linear contribution
c_{b,i} = w_spi1 * exp(g_{b,spi1}) * z_spi1(x_i) on the matched test windows of each biosample;
observed diff = mean(c_GM12878) - mean(c_K562). Permutation null (1000 draws, rng 0): the
biosample labels of the pooled GM12878+K562 matched windows are permuted, and each draw recomputes
the two means (with each label's own scale) and the diff. Reported: observed diff, null mean,
null 2.5/97.5 percentiles, one-sided p = (1 + #{null >= observed}) / (1000 + 1); R2 reads as
"positive with a permutation-null interval excluding 0" = observed > 0 and p < 0.05. Also reported:
the per-motif GM12878-minus-K562 differential table (top 20 by |diff|) and the scale contrast
exp(g_GM12878 - g_K562) per motif. Spi1 is located by JASPAR id MA0080.7 (the name in
jaspar2024_core_vert_nr.meme); if it is not among the 64 pooled seeds, R2 is reported as null with
the flag set (diagnostics print whether it survived selection). DEVIATION (pre-registered before
launch): the pooled data-driven top-64 does NOT contain MA0080.7 (rank 86 of 868 candidates on
the pooled 334-per-biosample training sample), so the joint CIM seeds the top-63 pooled
candidates plus a forced MA0080.7 - still 64 seeded filters as in exp 39, and decided on
selection grounds (the plan pre-specifies SPI1 as the R2 case; without a named SPI1 filter R2
is uncomputable). The run record reports spi1_seed_forced=true.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows, all three biosample parquets),
/input/jaspar (PxALabs/irg-jaspar2024).
Outputs: exp62_jointcim_seed{n}.json -> PxALabs/irg-cim-runs;
exp62_jointcim_seed{n}.safetensors + _meta.json -> PxALabs/irg-cim-models.
"""
import json, os, subprocess, sys, time

for _att in range(3):  # transient PyPI read timeouts happen on the cluster
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "pyarrow", "scipy", "safetensors"], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0: break
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import save_file
from scipy.stats import rankdata

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
SEED = int(sys.argv[1])
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
BIOS = ["tcell", "k562", "gm12878"]
NBIO = 3
GMX, KX = BIOS.index("gm12878"), BIOS.index("k562")
N_MOTIFS, WIDTH, N_SEEDED, RANK, BATCH = 128, 19, 64, 8, 256
EPOCHS, PATIENCE = (3, 2) if SMOKE else (30, 5)
LR, WD = 3e-3, 1e-4  # exp 39's CIM optimiser settings
PERM_DRAWS = 100 if SMOKE else 1000
SPI1_ID = "MA0080.7"
api = HfApi(token=tokn)
torch.manual_seed(SEED); np.random.seed(SEED)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data (helpers verbatim from the templates) ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i

dfs, MKs, trs, vas, tes = {}, {}, {}, {}, {}
for b in BIOS:
    db = pd.read_parquet(f"/input/win/{b}_gc_matched.parquet")
    if SMOKE:  # cap per split, balanced, per biosample
        keep = []
        for sp in ("train", "val", "test"):
            idx = np.where(db.split.values == sp)[0]
            pos = idx[db.label_binary.values[idx] == 1][: LIMIT // 2]
            neg = idx[db.label_binary.values[idx] == 0][: LIMIT // 2]
            keep += list(pos) + list(neg)
        db = db.iloc[np.sort(keep)].reset_index(drop=True)
    dfs[b] = db
for b in BIOS:
    d = dfs[b]
    seqs = d.sequence.tolist()
    Y_b = d.label_binary.values.astype(np.int64)
    tr_b, va_b, te_b = [(d.split.values == s) for s in ("train", "val", "test")]

    def cpg_oe(seqs_):
        out = np.zeros(len(seqs_), dtype=np.float32)
        for i, s in enumerate(seqs_):
            L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
            out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
        return out

    gc_b = d.gc.values.astype(np.float32); oe_b = cpg_oe(seqs)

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

    MKs[b] = matched_mask(gc_b[te_b], oe_b[te_b], Y_b[te_b])
    dfs[b] = d.assign(_y=Y_b)
    trs[b], vas[b], tes[b] = tr_b, va_b, te_b
    print(b, "train", tr_b.sum(), "val", va_b.sum(), "test", te_b.sum(), "matched", MKs[b].sum(), flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# pooled arrays: rows of all three biosamples in parquet order, each with its biosample index
XIs, Ys, splits_b, bio_idx = [], [], [], []
for bi, b in enumerate(BIOS):
    d = dfs[b]
    XIs.append(np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in d.sequence.tolist()]))
    Ys.append(d._y.values.astype(np.int64))
    splits_b.append(d.split.values)
    bio_idx.append(np.full(len(d), bi, dtype=np.int64))
XAll = np.concatenate(XIs); YAll = np.concatenate(Ys); BAll = np.concatenate(bio_idx)
pooled_split = np.concatenate(splits_b)
del XIs, Ys, splits_b, bio_idx
PTR = np.where(pooled_split == "train")[0]
PVA = np.where(pooled_split == "val")[0]
PTE = np.where(pooled_split == "test")[0]

OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a.astype(np.int64)).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- JASPAR seeds (pooled selection from training rows only, as exp 39) ----------
def parse_meme(path):
    motifs, names, cur, rows, width = {}, {}, None, [], 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("MOTIF "):
                parts = line.split()
                cur = parts[1]; names[cur] = parts[2] if len(parts) > 2 else cur; rows = []
            elif line.startswith("letter-probability matrix"):
                width = int(line.split("w=")[1].split()[0])
            elif cur and line.strip() and not line.startswith("MOTIF") and not line.startswith("letter"):
                parts = line.split()
                if len(parts) == 4:
                    try: rows.append([float(x) for x in parts])
                    except ValueError: pass
                    if len(rows) == width:
                        motifs[cur] = np.array(rows, dtype=np.float32); cur = None
    return motifs, names


motifs, mnames = parse_meme("/input/jaspar/jaspar2024_core_vert_nr.meme")
assert len(motifs) > 100, f"MEME parse failed: {len(motifs)} motifs"
fits = {k: v for k, v in motifs.items() if v.shape[0] <= WIDTH}
print(f"JASPAR motifs: {len(motifs)} total, {len(fits)} with width <= {WIDTH}", flush=True)


def pad_to_width(pwm):
    w = pwm.shape[0]
    if w == WIDTH: return pwm
    out = np.full((WIDTH, 4), 0.25, dtype=np.float32)
    off = (WIDTH - w) // 2
    out[off:off + w] = pwm
    return out


cand = {k: pad_to_width(v) for k, v in fits.items()}

# pooled sample: up to 334 train rows per biosample (rng 0)
rng0 = np.random.default_rng(0)
sub = np.concatenate([rng0.choice(np.where((pooled_split == "train") & (BAll == bi))[0],
                                  size=min(334, int(((pooled_split == "train") & (BAll == bi)).sum())), replace=False)
                      for bi in range(NBIO)])
xs = onehot(XAll[sub]).cuda()
scoring = {}
with torch.no_grad():
    for k, pwm in cand.items():
        w = torch.from_numpy(np.log(np.clip(pwm, 1e-4, None) / 0.25).T).float().cuda()
        s = F.conv1d(xs, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)
        scoring[k] = float(s.max(dim=2).values.mean())
top = sorted(scoring, key=scoring.get, reverse=True)[:N_SEEDED]
spi1_forced = False
if SPI1_ID not in top:
    # DEVIATION (documented in the header): the pooled data-driven top-64 does not contain
    # MA0080.7 (rank 86 of 868 candidates, verified on the pooled 334/biosample sample before
    # launch), which would make the plan's pre-specified R2 case (SPI1 up in GM12878)
    # uncomputable. The joint CIM seeds the top-63 pooled candidates plus a forced MA0080.7
    # (still 64 seeded filters, decided on selection grounds before any outcome was seen).
    spi1_forced = True
    top = top[:N_SEEDED - 1] + [SPI1_ID]
seed_logodds = torch.from_numpy(np.stack([np.log(np.clip(cand[k], 1e-4, None) / 0.25).T for k in top])).float()
spi1_in_seeds = SPI1_ID in top
print("seed motifs:", ", ".join(top[:8]), "...")
print("Spi1 (MA0080.7) among pooled seeds:", spi1_in_seeds, "(forced)" if spi1_forced else "", flush=True)


# ---------- joint CIM ----------
class JointCIM(nn.Module):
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
        self.bias = nn.Parameter(torch.zeros(NBIO))          # per-biosample bias
        self.gscale = nn.Parameter(torch.zeros(NBIO, N_MOTIFS))  # per-biosample motif scaling (log)

    def features(self, x):
        s = self.motif(x)
        s_rc = self.motif(rc(x)).flip(dims=[2])
        s = torch.maximum(s, s_rc)
        mx = s.max(dim=2).values
        return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)

    def forward(self, x, bidx):
        z = self.features(x)
        w_b = self.w.unsqueeze(0) * torch.exp(self.gscale)[bidx]  # (B, M) scaled linear weights
        lin = (z * w_b).sum(dim=1)
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)
        return self.bias[bidx] + lin + pair


model = JointCIM().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)


@torch.no_grad()
def predict(idx_np, bs=1024):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XAll[idx_np[i:i + bs]]).cuda()
        bb = torch.from_numpy(BAll[idx_np[i:i + bs]]).long().cuda()
        out.append(0.5 * (torch.sigmoid(model(xb, bb)) + torch.sigmoid(model(rc(xb), bb))).cpu())
    model.train(); return torch.cat(out).numpy()


best_val, best_state, patience = -1, None, 0
tri = PTR.copy()
rng = np.random.default_rng(SEED)
t0 = time.time()
for ep in range(EPOCHS):
    rng.shuffle(tri)
    for i in range(0, len(tri), BATCH):
        bi = tri[i:i + BATCH]
        xb = onehot(XAll[bi]).cuda(); yb = torch.from_numpy(YAll[bi]).float().cuda()
        bb = torch.from_numpy(BAll[bi]).long().cuda()
        flip = torch.rand(len(bi), device="cuda") < 0.5
        xb[flip] = rc(xb[flip])
        loss = (F.binary_cross_entropy_with_logits(model(xb, bb), yb)
                + 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    vaucs = []
    for bi, b in enumerate(BIOS):  # per-biosample val AUROC; early stop on their mean
        vb = PVA[BAll[PVA] == bi]
        vaucs.append(fast_auc(YAll[vb], predict(vb)))
    mean_auc = float(np.mean(vaucs))
    print(f"epoch {ep}: val AUCs {' '.join(f'{b}={a:.4f}' for b, a in zip(BIOS, vaucs))} mean {mean_auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if mean_auc > best_val:
        best_val, patience = mean_auc, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience += 1
        if patience >= PATIENCE: break
model.load_state_dict(best_state)
train_seconds = round(time.time() - t0, 1)

# ---------- per-biosample evaluation vs exp 39 ----------
res = {"seed": SEED, "smoke": SMOKE, "biosamples": BIOS, "per_biosample": {},
       "val_mean_auc": best_val, "train_seconds": train_seconds,
       "seed_jaspar_ids": top, "spi1_in_seeds": bool(spi1_in_seeds), "spi1_seed_forced": bool(spi1_forced)}
exp39 = {}
for b in BIOS:
    bi = BIOS.index(b)
    tb = PTE[BAll[PTE] == bi]  # pooled test rows of this biosample, in the parquet's row order
    yb = YAll[tb]
    mk_b = np.zeros(len(yb), dtype=bool)
    mk_b[np.where(MKs[b])[0]] = True  # MKs[b] indexes the same test rows in the same order
    pv = predict(tb)
    full, matched = fast_auc(yb, pv), fast_auc(yb[mk_b], pv[mk_b])
    entry = {"full_auc": full, "matched_auc": matched, "n_test": int(len(tb)), "n_matched": int(mk_b.sum()),
             "full_minus_matched_gap": full - matched}
    try:
        p39 = hf_hub_download(RUNS_REPO, f"{b}_full_seed{SEED}.json", repo_type="dataset", token=tokn)
        r39 = json.load(open(p39))
        entry["exp39_matched_auc"] = r39["matched_auc"]
        entry["joint_minus_exp39_matched"] = matched - r39["matched_auc"]
        entry["within_0.01"] = bool(abs(matched - r39["matched_auc"]) <= 0.01)
        exp39[b] = r39["matched_auc"]
    except Exception as e:
        entry["exp39_error"] = str(e)[:200]
    res["per_biosample"][b] = entry
    print(b, json.dumps(entry), flush=True)

# ---------- R2: Spi1 differential (GM12878 - K562) with permutation null ----------
r2 = {"spi1_in_seeds": bool(spi1_in_seeds)}
if spi1_in_seeds:
    sidx = top.index(SPI1_ID)
    zb = {}
    for b in ("gm12878", "k562"):
        bi = BIOS.index(b)
        tb = PTE[BAll[PTE] == bi]
        mk_b = np.zeros(len(tb), dtype=bool)
        mk_b[np.where(MKs[b])[0]] = True
        rows = tb[mk_b]
        zs = []
        with torch.no_grad():
            for i in range(0, len(rows), 1024):
                zs.append(model.features(onehot(XAll[rows[i:i + 1024]]).cuda()).cpu())
        zb[b] = torch.cat(zs)  # (n_b, M)
    w_np = model.w.detach().cpu().numpy()
    g_np = model.gscale.detach().cpu().numpy()
    s_g, s_k = zb["gm12878"][:, sidx].numpy(), zb["k562"][:, sidx].numpy()
    c_g = w_np[sidx] * np.exp(g_np[GMX, sidx]) * s_g
    c_k = w_np[sidx] * np.exp(g_np[KX, sidx]) * s_k
    observed = float(c_g.mean() - c_k.mean())
    prng = np.random.default_rng(0)
    pooled_z = np.concatenate([s_g, s_k]); n_g = len(s_g)
    null = []
    for _ in range(PERM_DRAWS):
        perm = prng.permutation(len(pooled_z))
        gg, kk = pooled_z[perm[:n_g]], pooled_z[perm[n_g:]]
        null.append(w_np[sidx] * (np.exp(g_np[GMX, sidx]) * gg.mean() - np.exp(g_np[KX, sidx]) * kk.mean()))
    null = np.array(null)
    r2.update({"observed_gm12878_minus_k562": observed,
               "null_mean": float(null.mean()),
               "null_lo": float(np.percentile(null, 2.5)), "null_hi": float(np.percentile(null, 97.5)),
               "perm_p_one_sided": float((1 + (null >= observed).sum()) / (PERM_DRAWS + 1)),
               "perm_draws": PERM_DRAWS,
               "spi1_scale_ratio_gm12878_over_k562": float(np.exp(g_np[GMX, sidx] - g_np[KX, sidx])),
               "mean_contribution_gm12878": float(c_g.mean()), "mean_contribution_k562": float(c_k.mean())})
    # differential table across all motifs (top 20 by |diff|), for the reported motif shifts
    zg = zb["gm12878"].numpy(); zk = zb["k562"].numpy()
    cg_all = w_np * np.exp(g_np[GMX])[None, :] * zg
    ck_all = w_np * np.exp(g_np[KX])[None, :] * zk
    diffs = cg_all.mean(0) - ck_all.mean(0)
    order = np.argsort(-np.abs(diffs))[:20]
    r2["top_diff_motifs"] = [{"index": int(i), "jaspar": top[i] if i < N_SEEDED else None,
                              "name": mnames.get(top[i]) if i < N_SEEDED else None,
                              "gm12878_minus_k562": float(diffs[i]),
                              "scale_ratio": float(np.exp(g_np[GMX, i] - g_np[KX, i]))} for i in order]
res["r2_spi1"] = r2

# ---------- upload ----------
tag = f"jointcim_seed{SEED}" + ("_smoke" if SMOKE else "")
save_file({k: v.contiguous() for k, v in best_state.items()}, "model.safetensors")
api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"{PFX}exp62_{tag}.safetensors",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp62 joint CIM seed{SEED}")
jdump({"seed_jaspar_ids": top, "biosamples": BIOS, "seed": SEED, "n_motifs": N_MOTIFS,
       "width": WIDTH, "rank": RANK, "n_seeded": N_SEEDED, "model": "JointCIM (per-bio bias + per-bio linear motif scaling, shared pair terms)"},
      "meta.json")
api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{PFX}exp62_{tag}_meta.json",
                repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp62 joint CIM seed{SEED} meta")
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp62_jointcim_seed{SEED}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp62 joint CIM seed{SEED} results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
