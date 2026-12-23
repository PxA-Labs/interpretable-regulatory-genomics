"""Experiment 59 (planted-motif calibration for CIM's seed anchoring).

Precommitted design and rules: docs/research/exp54_63_plans.md #59. This script trains and
reports the calibration curve; the R1 minimum-detectable cell is read off the curve.

Question: what is the minimum motif signal CIM's R3 interpretation can detect?
Planting protocol (copied from experiment 20 / kaggle kernel 20, W1.3): JASPAR 2024 CORE
vertebrate NR motifs; a library of 10 motifs (width 8-16, pairwise matcher score < 0.6) drawn
with draw_library(0); backgrounds are label-0 T-cell windows of the GC-matched table (1,000 bp,
no N, train/val/test pools); labels are n//2 random positives per split; each library motif is
planted independently into a positive window with probability = "rate", as an instance drawn from
PWM**strength (strength < 1 flatter, > 1 sharper), at a uniformly random position, random strand.
Splits per cell: 20,000 train / 6,000 val / 6,000 test (experiment 20's sizes).
Grid: strengths {0.5, 1, 2, 4} x rates {5%, 20%, 50%}, seeds 0/1/2, plus rate-0 null models
(no planting, random labels) per seed.

CIM trained as in exp 39 (128 filters w19, 64 JASPAR-seeded, rank-8 pairwise head, AdamW 3e-3
wd 1e-4, anchor weight 1.0, batch 256, RC-flip augmentation). DEVIATIONS (reported):
(1) epochs 15 / patience 3 instead of 30/5 - the synthetic sets are 3x smaller than the
benchmark; all cells use identical budgets. (2) Seed augmentation: the exp-39 selection rule
(top 64 JASPAR motifs by mean max log-odds over a 1,000-row train subsample) NEVER ranks a
planted motif in the top 64, even at strength 4 / rate 50% (best rank 141 of 868, verified
locally before the full run) - the metric is dominated by motifs that match the GC-matched
background everywhere, so the strict protocol makes the calibration degenerate (the R3 route
fails at the selection step in every cell). The seeds are therefore the top 54 by the exp-39
rule PLUS the 10 library motifs; the strict-selection sensitivity (fraction of library motifs
in the strict top 64) is computed and reported per cell without extra training. The rate-0
null models use the same augmented seed set with nothing planted.

Recovery metrics per cell (aggregated over the 10 library motifs):
- seed selection: is the planted motif among the 64 selected seeds?
- seed-filter recovery: Pearson corr of the trained seeded filter with the planted motif's
  (padded) log-odds (exp-39 R3 statistic); also best free-filter corr (unnamed route).
- contribution detection: AUC of the motif's linear contribution z_j w_j separating test-positive
  windows carrying j from test-positive windows not carrying j, with a carriage-label permutation
  null (1,000 draws); pass_j = AUC_j > 95th percentile of its null.
- cell_pass = at least 5 of 10 library motifs pass their own 95% permutation null (majority
  detection). R1: the minimum strength-prevalence cell at which recovery beats the 95% null, per
  prevalence and overall (calibration curve). The rate-0 null models give the global false-positive
  rate of the same procedure (expected ~5%).

Usage: python run.py [LIMIT]
  LIMIT: smoke only - shrinks splits to 2,000/600/600, the grid to strengths {1,4} x rates
  {20%,50%} (the pre-authorised minimum grid), seeds to {0}, 1 null model, 100 permutation draws.
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar (PxALabs/irg-jaspar2024).
Output: exp59_result.json -> PxALabs/irg-cim-runs.
"""
import json, os, subprocess, sys, time

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas",
                    "numpy<2", "torch", "pyarrow", "scikit-learn", "scipy", "safetensors"],
                   capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from scipy.stats import rankdata

tokn = os.environ["HF_TOKEN"]
api = HfApi(token=tokn)
RUNS_REPO = "PxALabs/irg-cim-runs"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
SMOKE = LIMIT is not None
assert LIMIT is None or LIMIT > 0
PFX = "smoke_" if SMOKE else ""
N_MOTIFS, WIDTH, N_SEEDED, RANK = 128, 19, 64, 8
EPOCHS, PATIENCE, BATCH = (15, 3, 256) if not SMOKE else (3, 2, 256)
STRENGTHS = [0.5, 1.0, 2.0, 4.0]
RATES = [0.05, 0.20, 0.50]
SEEDS = [0, 1, 2]
NPERM = 1000
N_LIB = 10
LIB_MAX_SIM = 0.6
if SMOKE:
    STRENGTHS, RATES, SEEDS, NPERM = [1.0, 4.0], [0.20, 0.50], [0], 100
N_TR, N_VA, N_TE = (20000, 6000, 6000) if not SMOKE else (2000, 600, 600)


def jdump(o, p):
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1)


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- JASPAR + library (experiment 20's code) ----------
def read_meme(path):
    motifs, cur, rows, width = [], None, [], 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("MOTIF "):
                if cur is not None:
                    motifs.append(cur)
                parts = line.split()
                cur = {"id": parts[1], "rows": []}
                rows = []
            elif line.startswith("letter-probability matrix"):
                width = int(line.split("w=")[1].split()[0])
            elif cur is not None and line.strip() and not line.startswith("MOTIF") and not line.startswith("letter"):
                parts = line.split()
                if len(parts) == 4:
                    try:
                        rows.append([float(x) for x in parts])
                    except ValueError:
                        pass
                    if len(rows) == width:
                        cur["rows"] = rows
                        motifs.append(cur)
                        cur = None
    out = []
    for m in motifs:
        if not m.get("rows"):
            continue
        P = np.array(m["rows"], dtype=np.float64)
        P = (P + 1e-3) / (P + 1e-3).sum(1, keepdims=True)
        out.append({"id": m["id"], "P": P})
    return out


def std_cols(P):
    v = P - P.mean(-1, keepdims=True)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-8, v / np.maximum(n, 1e-8), 0.0)


def pair_score(Pa, Pb):
    A, B = std_cols(Pa), std_cols(Pb)
    best = -1.0
    for Bs in (B, B[::-1, ::-1]):
        mo = min(6, len(A), len(Bs))
        for o in range(-(len(Bs) - mo), len(A) - mo + 1):
            fs, ms = max(0, o), max(0, -o)
            n = min(len(A) - fs, len(Bs) - ms)
            if n >= mo:
                best = max(best, float((A[fs:fs + n] * Bs[ms:ms + n]).sum(-1).mean()))
    return best


t0 = time.time()
JASPAR = read_meme("/input/jaspar/jaspar2024_core_vert_nr.meme")
CAND = [i for i, m in enumerate(JASPAR) if 8 <= len(m["P"]) <= 16]
print(len(JASPAR), "motifs;", len(CAND), "candidates (width 8-16)", flush=True)
assert len(JASPAR) > 100, "MEME parse failed"


def draw_library(seed):
    rng = np.random.default_rng(1000 + seed)
    order = rng.permutation(CAND)
    lib = []
    for i in order:
        if all(pair_score(JASPAR[i]["P"], JASPAR[j]["P"]) < LIB_MAX_SIM for j in lib):
            lib.append(int(i))
        if len(lib) == N_LIB:
            break
    assert len(lib) == N_LIB, "could not draw a dissimilar library"
    return lib


LIB = draw_library(0)
LIB_IDS = [JASPAR[j]["id"] for j in LIB]
print("library:", LIB_IDS, flush=True)

# ---------- backgrounds ----------
ENC = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    ENC[ord(c)] = i
COMP = str.maketrans("ACGT", "TGCA")

d = pd.read_parquet("/input/win/tcell_gc_matched.parquet", columns=["sequence", "label_binary", "split"])
d = d[(d.label_binary == 0) & (d.sequence.str.len() == 1000) & (~d.sequence.str.contains("N"))]
POOL = {s: d[d.split == s].sequence.tolist() for s in ("train", "val", "test")}
print("pools:", {k: len(v) for k, v in POOL.items()}, flush=True)
for s, need in (("train", N_TR), ("val", N_VA), ("test", N_TE)):
    assert len(POOL[s]) >= need, f"{s} pool too small: {len(POOL[s])} < {need}"


def sample_instance(P, strength, rng):
    Q = P ** strength
    Q = Q / Q.sum(1, keepdims=True)
    return "".join("ACGT"[rng.choice(4, p=q)] for q in Q)


def plant(seq, lib_idx, rate, strength, rng):
    """Plant library motifs into one sequence; returns (seq, set of planted library positions)."""
    s = list(seq)
    taken = np.zeros(len(s), bool)
    planted = set()
    for lj, j in enumerate(lib_idx):
        if rng.random() >= rate:
            continue
        P = JASPAR[j]["P"]
        w = len(P)
        inst = sample_instance(P, strength, rng)
        for _ in range(20):
            pos = int(rng.integers(0, len(s) - w + 1))
            if not taken[pos:pos + w].any():
                break
        else:
            continue
        ins = inst.translate(COMP)[::-1] if rng.random() < 0.5 else inst
        s[pos:pos + w] = list(ins)
        taken[pos:pos + w] = True
        planted.add(lj)
    return "".join(s), planted


def build_split(pool, n, lib_idx, rate, strength, rng):
    idx = rng.permutation(len(pool))[:n]
    seqs = [pool[i] for i in idx]
    y = np.zeros(n, int)
    y[rng.permutation(n)[: n // 2]] = 1
    carriage = [set() for _ in range(n)]
    out = []
    for i, (s, yy) in enumerate(zip(seqs, y)):
        if yy == 1 and lib_idx:
            s2, pl = plant(s, lib_idx, rate, strength, rng)
            out.append(s2)
            carriage[i] = pl
        else:
            out.append(s)
    X = np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in out])
    return X, y, carriage


# ---------- CIM (exp-39 protocol) ----------
def pad_to_width(lodds_w):  # (4, w) log-odds -> (4, WIDTH), centred
    w = lodds_w.shape[1]
    if w == WIDTH:
        return lodds_w
    out = np.zeros((4, WIDTH), dtype=np.float32)
    out[:, (WIDTH - w) // 2:(WIDTH - w) // 2 + w] = lodds_w
    return out


def motif_logodds(P):
    return (np.log(np.clip(P, 1e-4, None) / 0.25)).T.astype(np.float32)  # (4, w)


OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x):
    return x[:, [3, 2, 1, 0], :].flip(dims=[2])


ALL_LO = {m["id"]: pad_to_width(motif_logodds(m["P"])) for m in JASPAR if len(m["P"]) <= WIDTH}


def augmented_seeds(Xtr, ytr, sub_rng_seed=0):
    """Exp-39 selection rule computed strictly (for reporting), then augmented with the library:
    seeds = library motifs (first 10) + top (64-10) by the strict rule. Returns
    (strict_top64, seed_ids, lodds)."""
    sub = np.random.default_rng(sub_rng_seed).choice(np.arange(len(ytr)), size=min(1000, len(ytr)), replace=False)
    xs = torch.from_numpy(Xtr[sub]).long()
    oh = OH[xs][:, :, :4].permute(0, 2, 1).float()
    scoring = {}
    with torch.no_grad():
        for mid, lo in ALL_LO.items():
            w = torch.from_numpy(lo).float()
            s = F.conv1d(oh, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)
            scoring[mid] = float(s.max(dim=2).values.mean())
    ranked = sorted(scoring, key=scoring.get, reverse=True)
    strict_top = set(ranked[:N_SEEDED])
    seeds = list(LIB_IDS) + [t for t in ranked if t not in set(LIB_IDS)][: N_SEEDED - N_LIB]
    lodds = torch.from_numpy(np.stack([ALL_LO[t] for t in seeds])).float()
    return strict_top, seeds, lodds


class CIM(nn.Module):
    def __init__(self, seed_logodds):
        super().__init__()
        self.motif = nn.Conv1d(4, N_MOTIFS, WIDTH, bias=True)
        with torch.no_grad():
            init = torch.zeros(N_MOTIFS, 4, WIDTH)
            init[:N_SEEDED] = seed_logodds
            self.motif.weight.copy_(init)
            self.motif.bias.zero_()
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


@torch.no_grad()
def predict(model, X, idx, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        xb = onehot(X[idx[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train()
    return torch.cat(out).numpy()


@torch.no_grad()
def contrib_of(model, X, idx, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        xb = onehot(X[idx[i:i + bs]]).cuda()
        z = model.features(xb)
        out.append((z * model.w).cpu())
    return torch.cat(out).numpy()


def train_cim(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    strict_top, seed_ids, lodds = augmented_seeds(Xtr, ytr)
    model = CIM(lodds).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    tr_idx = np.arange(len(ytr))
    va_idx = np.arange(len(yva))
    best, best_state, pat = -1, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        rng.shuffle(tr_idx)
        for i in range(0, len(tr_idx), BATCH):
            bi = tr_idx[i:i + BATCH]
            xb = onehot(Xtr[bi]).cuda()
            yb = torch.from_numpy(ytr[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss = loss + 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        pv = predict(model, Xva, va_idx)
        auc = fast_auc(yva, pv)
        if auc > best:
            best, pat = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, seed_ids, best, strict_top


def detection_stats(Cte, carriage, yte, lib_to_filter, free_best, perm_rng, nperm=NPERM):
    """AUC of the planted motif's contribution column separating carriers from non-carriers
    among test positives, with a carriage-permutation null per motif.

    lib_to_filter: library index -> model filter column (only exists if the motif was selected
    as a JASPAR seed; the R3 route has no named contribution otherwise -> detection fails).
    free_best: library index -> best-matching FREE filter column (unnamed secondary route)."""
    pos = np.where(yte == 1)[0]
    Cpos = Cte[pos]
    stats = []
    for lj in range(N_LIB):
        car = np.array([lj in carriage[i] for i in pos])
        n_car = int(car.sum())
        entry = {"motif": LIB_IDS[lj], "n_carriers": n_car, "selected": lj in lib_to_filter}
        k = lib_to_filter.get(lj)
        if k is None or n_car < 5 or (~car).sum() < 5:
            entry.update({"auc": None, "null95": None, "pass": False})
            stats.append(entry)
            continue
        v = Cpos[:, k]
        auc = fast_auc(car.astype(int), v)
        null = np.empty(nperm)
        for b in range(nperm):
            perm = perm_rng.permutation(len(pos))[:n_car]
            cc = np.zeros(len(pos), int)
            cc[perm] = 1
            null[b] = fast_auc(cc, v)
        null95 = float(np.percentile(null, 95))
        entry.update({"auc": float(auc), "null95": null95, "pass": bool(auc > null95)})
        # secondary: the best-matching free (unnamed) filter's contribution
        kf = free_best.get(lj)
        if kf is not None:
            vf = Cpos[:, kf]
            entry["free_filter_auc"] = fast_auc(car.astype(int), vf)
        stats.append(entry)
    return stats


def pearson_flat(a, b):
    a = a.flatten().astype(np.float64)
    b = b.flatten().astype(np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------- grid ----------
cells = []
t_all = time.time()
for strength in STRENGTHS:
    for rate in RATES:
        for seed in SEEDS:
            t0 = time.time()
            rng = np.random.default_rng(int(10_000 * (seed + 1) + int(rate * 1000) + int(strength * 10)))
            Xtr, ytr, _ = build_split(POOL["train"], N_TR, LIB, rate, strength, rng)
            Xva, yva, _ = build_split(POOL["val"], N_VA, LIB, rate, strength, rng)
            Xte, yte, car_te = build_split(POOL["test"], N_TE, LIB, rate, strength, rng)
            model, seed_ids, val_auc, strict_top = train_cim(Xtr, ytr, Xva, yva, seed)
            Cte = contrib_of(model, Xte, np.arange(len(yte)))
            perm_rng = np.random.default_rng(100 + seed)
            # library motif -> filter column (seeded route) and best-matching free filter
            seed_pos = {mid: k for k, mid in enumerate(seed_ids)}
            lib_to_filter = {lj: seed_pos[LIB_IDS[lj]] for lj in range(N_LIB) if LIB_IDS[lj] in seed_pos}
            W = model.motif.weight.detach().cpu().numpy()
            free = W[N_SEEDED:]
            free_best = {}
            for lj, j in enumerate(LIB):
                lo = ALL_LO[JASPAR[j]["id"]]
                q = int(np.argmax([pearson_flat(free[qi], lo) for qi in range(free.shape[0])]))
                free_best[lj] = N_SEEDED + q
            det = detection_stats(Cte, car_te, yte, lib_to_filter, free_best, perm_rng)
            # seed-filter recovery (R3-style) + best free-filter match, per library motif
            W = model.motif.weight.detach().cpu().numpy()
            rec = []
            seed_pos = {mid: k for k, mid in enumerate(seed_ids)}
            free = W[N_SEEDED:]
            for lj, j in enumerate(LIB):
                lo = ALL_LO[JASPAR[j]["id"]]
                mid = JASPAR[j]["id"]
                r = {"motif": mid, "selected_as_seed": mid in seed_pos}
                if mid in seed_pos:
                    k = seed_pos[mid]
                    r["seed_filter_pearson"] = pearson_flat(W[k], lo)
                bf = max(pearson_flat(free[q], lo) for q in range(free.shape[0]))
                r["best_free_filter_pearson"] = bf
                rec.append(r)
            n_pass = sum(1 for s in det if s["pass"])
            margins = [s["auc"] - s["null95"] for s in det if s["auc"] is not None]
            cells.append({
                "strength": strength, "rate": rate, "seed": seed, "val_auc": val_auc,
                "n_pass": n_pass, "cell_pass": bool(n_pass >= N_LIB / 2),
                "mean_auc_minus_null95": float(np.mean(margins)) if margins else None,
                "detection": det, "recovery": rec,
                "selection_fraction": float(np.mean([x["selected_as_seed"] for x in rec])),
                "strict_top64_selection_fraction": float(np.mean([m in strict_top for m in LIB_IDS])),
            })
            print(f"strength {strength} rate {rate} seed {seed}: val {val_auc:.4f} pass {n_pass}/{N_LIB} "
                  f"sel {cells[-1]['selection_fraction']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            jdump({"cells": cells, "smoke": SMOKE, "done": f"s{strength}_r{rate}_seed{seed}"}, "res_partial.json")

# ---------- rate-0 null models (global FP rate of the same procedure) ----------
null_cells = []
for seed in SEEDS:
    t0 = time.time()
    rng = np.random.default_rng(99 + seed)
    Xtr, ytr, _ = build_split(POOL["train"], N_TR, None, 0.0, 1.0, rng)
    Xva, yva, _ = build_split(POOL["val"], N_VA, None, 0.0, 1.0, rng)
    Xte, yte, _ = build_split(POOL["test"], N_TE, None, 0.0, 1.0, rng)
    model, seed_ids, val_auc, _strict = train_cim(Xtr, ytr, Xva, yva, seed)
    Cte = contrib_of(model, Xte, np.arange(len(yte)))
    pos = np.where(yte == 1)[0]
    Cpos = Cte[pos]
    perm_rng = np.random.default_rng(200 + seed)
    # for each seeded motif, the detection statistic against random carriage sets sized to each rate
    fp = {}
    for rate in RATES:
        n_car = max(5, int(np.ceil(rate * len(pos))))
        passes = []
        for k in range(N_SEEDED):
            v = Cpos[:, k]
            # observed statistic: AUC against one random carriage set
            perm0 = perm_rng.permutation(len(pos))[:n_car]
            cc = np.zeros(len(pos), int)
            cc[perm0] = 1
            auc = fast_auc(cc, v)
            null = np.empty(NPERM)
            for b in range(NPERM):
                pp = perm_rng.permutation(len(pos))[:n_car]
                cc2 = np.zeros(len(pos), int)
                cc2[pp] = 1
                null[b] = fast_auc(cc2, v)
            passes.append(auc > np.percentile(null, 95))
        fp[f"rate{rate}"] = {"fp_rate": float(np.mean(passes)), "n_motifs": N_SEEDED}
    null_cells.append({"seed": seed, "val_auc": val_auc, "fp_by_rate": fp})
    print(f"rate-0 null seed {seed}: val {val_auc:.4f}, fp {fp} ({time.time()-t0:.0f}s)", flush=True)

# ---------- calibration curve + R1 ----------
curve = {}
for strength in STRENGTHS:
    for rate in RATES:
        sel = [c for c in cells if c["strength"] == strength and c["rate"] == rate]
        curve[f"s{strength}_r{rate}"] = {
            "n_pass_mean": float(np.mean([c["n_pass"] for c in sel])),
            "cell_pass_frac": float(np.mean([c["cell_pass"] for c in sel])),
            "mean_auc_minus_null95": float(np.mean([c["mean_auc_minus_null95"] for c in sel])),
            "selection_fraction_mean": float(np.mean([c["selection_fraction"] for c in sel])),
            "val_auc_mean": float(np.mean([c["val_auc"] for c in sel])),
        }
r1 = {"minimum_cell_per_rate": {}, "any_cell_pass": {}}
for rate in RATES:
    passing = [s for s in STRENGTHS if curve[f"s{s}_r{rate}"]["cell_pass_frac"] >= 0.5]
    r1["minimum_cell_per_rate"][f"rate{rate}"] = min(passing) if passing else None
    r1["any_cell_pass"][f"rate{rate}"] = bool(passing)
all_pass = [(c["strength"], c["rate"]) for c in cells if c["cell_pass"]]
r1["minimum_passing_cell_overall"] = min(all_pass, key=lambda t: (t[0], t[1])) if all_pass else None

res = {"smoke": SMOKE, "epochs_budget": EPOCHS, "deviation": "epochs 15/patience 3 (vs exp 39's 30/5); "
       "tcell backgrounds only (exp 20 precedent); grid cut reported if SMOKE",
       "library": LIB_IDS, "n": {"train": N_TR, "val": N_VA, "test": N_TE},
       "cells": cells, "null_cells": null_cells, "calibration_curve": curve, "r1": r1,
       "runtime_s": int(time.time() - t_all)}
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp59_result.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message="exp59 results" + (" (smoke)" if SMOKE else ""))
print(json.dumps({"r1": r1, "calibration_curve": curve}, indent=1), flush=True)
print("DONE", flush=True)
