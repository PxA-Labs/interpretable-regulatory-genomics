"""Experiment 49 (planted-spacing grammar probe): can CIM's pair head read spacing at all?

Precommitted design and rules: docs/research/exp49_53_plans.md section 49. Exp 39's pairwise
terms were neutral on real data; this probe asks whether they can represent spacing even when
spacing is the ONLY label-relevant signal (H0 = they cannot).

Usage: python probe.py [LIMIT]
  LIMIT: optional pair-count cap per split (smoke only; never for the full run)

Design. Backgrounds: the benchmark's GC-matched negative windows (gm12878, as in run 22's
planted grammar; this probe is not biosample-specific), full 1,000 bp, per split, windows
containing any planted consensus (or its reverse complement) removed; backgrounds are shared
across cells, fresh planting per cell. Motif pairs (JASPAR consensus sequences, argmax base
per PWM column; no standalone TAL1 exists in jaspar2024_core_vert_nr, so the GATA1 pair uses
TAL1::TCF3 - the only TAL1-containing entry - reported as a deviation):
  SPI1+IRF8     MA0080.7 + MA0652.2   (13bp + 13bp)
  GATA1+TAL1    MA0035.5 + MA0091.2   ( 7bp + 10bp)
  JUN+FOS       MA0488.2 + MA0476.2   (10bp +  8bp)
Per cell (pair, spacing g in {5, 10, 25, 50, 100, 200}):
  positive = motif A then motif B, gap g bases, inserted at a uniformly random position, the
             second motif in a per-instance random orientation (B as-is vs reverse-complement,
             i.e. "both orientations" mixed within the cell, identically for positives and
             negatives so the k-mer content of the two arms stays matched in distribution);
  negative  = the same two motifs on the SAME background (paired, run-22 protocol) at a fresh
              random position and orientation, gap g2 ~ U[0, 250] with |g2 - g| >= 3 (same motif
              content; only spacing differs).
Validity control (added, run-22 gate-b analogue): one presence cell per pair (positives carry
the pair at g=10, negatives carry no insert; both models must reach AUROC >= 0.95 or the probe
pipeline is broken). Paired 1-3-mer composition difference between arms is reported per cell.
Models: CIM exactly as exp 39 (128 filters, width 19, 64 JASPAR-seeded from the pair's g=10
training rows - seeded once per pair and shared across that pair's spacings so the feature
dictionary is identical within a pair - rank-8 pair terms, anchor loss 1.0, AdamW 3e-3, batch
256, <= 30 epochs, patience 5, RC-flip augmentation, strand-averaged prediction) and
ShallowCNN exactly as exp 42 (nf 128, k 15, AdamW 1e-3 wd 0.01, batch 256, <= 40 epochs,
patience 8). Seeds 0/1 per cell; per-seed and 2-seed-ensemble metrics are reported.
Metric (the pair-term contribution): AUROC(full logits) - AUROC(logits with the pair term
zeroed), on the test pairs, plus the mean |pair term| and its point-biserial label correlation.
Rule R1 (applied in the summary): pass if the pair-term contribution differs across spacings
with a bootstrap-positive slope (B=2000, test-pair resampling within cells); H0 = the pair head
cannot represent spacing even when it is the only signal.
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar (PxALabs/irg-jaspar2024).
Outputs: result JSONs -> PxALabs/irg-cim-runs as exp49_{pair}_{cell}.json (+ exp49_summary.json).
"""
import json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
RUNS_REPO = "PxALabs/irg-cim-runs"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
BIO_BG = "gm12878"
SPACINGS = [5, 10, 25, 50, 100, 200]
NEG_GAP_MAX = 250
PAIRS = [("SPI1xIRF8", "MA0080.7", "MA0652.2"),
         ("GATA1xTAL1", "MA0035.5", "MA0091.2"),
         ("JUNxFOS", "MA0488.2", "MA0476.2")]
N_MOTIFS, WIDTH, N_SEEDED, RANK, EPOCHS_CIM, PATIENCE_CIM, BATCH = 128, 19, 64, 8, 30, 5, 256
NF, KW, EPOCHS_CNN, PATIENCE_CNN, LR_CNN, WD_CNN = 128, 15, 40, 8, 1e-3, 0.01
SEEDS = [0, 1]
NTR, NVAL, NTEST = 3000, 1000, 2000
B_BOOT = 2000
if SMOKE:
    PAIRS = [PAIRS[0]]; SPACINGS = [5, 50]; NTR, NVAL, NTEST = 400, 150, 300
    SEEDS = [0]; EPOCHS_CIM, PATIENCE_CIM, EPOCHS_CNN, PATIENCE_CNN, B_BOOT = 3, 2, 3, 2, 30

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas",
                    "numpy", "torch", "pyarrow", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from scipy.stats import rankdata

api = HfApi(token=tokn)
T0 = time.time()


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- JASPAR: consensus sequences for planting + seed motifs for CIM ----------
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


def pad_to_width(pwm):
    w = pwm.shape[0]
    if w == WIDTH: return pwm
    out = np.full((WIDTH, 4), 0.25, dtype=np.float32)
    off = (WIDTH - w) // 2
    out[off:off + w] = pwm
    return out


cand = {k: pad_to_width(v) for k, v in fits.items()}


def consensus(pwm):  # argmax base per column, A<C<G<T on ties (deterministic)
    return "".join("ACGT"[int(i)] for i in pwm.argmax(1))


def rc_str(s): return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


CONSENSUS = {}
for pname, acc_a, acc_b in PAIRS:
    CONSENSUS[pname] = (consensus(motifs[acc_a]), consensus(motifs[acc_b]), acc_a, acc_b)
    print(pname, "A =", CONSENSUS[pname][0], "B =", CONSENSUS[pname][1], flush=True)

LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
enc = lambda s: np.array([LUT[ord(c)] for c in s], dtype=np.uint8)


RC_LUT = np.array([3, 2, 1, 0], dtype=np.uint8)


def rc_arr(a): return RC_LUT[a][::-1]  # complement each base, then reverse


# ---------- backgrounds: gm12878 GC-matched negatives, motif-free, per split ----------
d = pd.read_parquet(f"/input/win/{BIO_BG}_gc_matched.parquet")
d = d[d.label_binary == 0]
BAD = set()
for ca, cb, _, _ in CONSENSUS.values():
    BAD.add(ca); BAD.add(rc_str(ca)); BAD.add(cb); BAD.add(rc_str(cb))
need = {"train": NTR, "val": NVAL, "test": NTEST}
rng_bg = np.random.default_rng(2024)
BG = {}
for sp, nn_ in need.items():
    ss = d[d.split == sp].sequence.values
    ss = ss[rng_bg.permutation(len(ss))]
    keep = []
    for s in ss:
        if len(s) != 1000: continue
        if set(s) <= set("ACGT") and not any(b in s for b in BAD):
            keep.append(s)
        if len(keep) == nn_: break
    assert len(keep) == nn_, f"only {len(keep)} usable backgrounds in split {sp}, need {nn_}"
    BG[sp] = np.stack([enc(s) for s in keep])
    print(sp, "backgrounds", BG[sp].shape, flush=True)
L = 1000


# ---------- planting ----------
def plant_pair(bg, cons_a, cons_b, g, rng, presence=False):
    """bg (N,L) -> X (2N,L), y: pos = A + gap g + B (per-instance orientation); neg per design."""
    N = len(bg)
    A, B = enc(cons_a), enc(cons_b)
    la, lb = len(A), len(B)
    X = np.concatenate([bg, bg]).astype(np.uint8)
    orient = rng.integers(0, 2, size=2 * N)
    span = la + g + lb
    for i in range(N):
        p = int(rng.integers(0, L - span + 1))
        X[i, p:p + la] = A
        X[i, p + la + g:p + la + g + lb] = B if orient[i] == 0 else rc_arr(B)
        if presence:
            continue
        while True:
            g2 = int(rng.integers(0, NEG_GAP_MAX + 1))
            if abs(g2 - g) >= 3: break
        p2 = int(rng.integers(0, L - (la + g2 + lb) + 1))
        X[N + i, p2:p2 + la] = A
        X[N + i, p2 + la + g2:p2 + la + g2 + lb] = B if orient[N + i] == 0 else rc_arr(B)
    y = np.r_[np.ones(N), np.zeros(N)].astype(np.int64)
    return X, y


def kmer_freq_comp(X, kmax=3):  # 1-3-mer frequencies, for the paired composition diagnostic
    outs = []
    for k in (1, 2, 3):
        n = X.shape[1] - k + 1
        idx = np.zeros((X.shape[0], n), dtype=np.int64)
        for j in range(k):
            idx = idx * 4 + X[:, j:j + n]
        off = idx + (np.arange(X.shape[0]) * 4 ** k)[:, None]
        c = np.bincount(off.ravel(), minlength=X.shape[0] * 4 ** k).reshape(X.shape[0], 4 ** k).astype(np.float32)
        outs.append(c / n)
    return np.concatenate(outs, axis=1)


OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class ShallowCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, NF, KW, padding=KW // 2)
        self.fc = nn.Linear(NF, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return self.fc(h).squeeze(-1)


class CIM(nn.Module):  # exp-39 full model (z-max standardisation, rank-8 pair terms)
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

    def logits_parts(self, x):
        z = self.features(x)
        lin = z @ self.w
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)
        return self.bias + lin + pair, pair

    def forward(self, x):
        return self.logits_parts(x)


@torch.no_grad()
def predict_cnn(model, X, bs=2048):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = onehot(X[i:i + bs]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


@torch.no_grad()
def predict_cim(model, X, bs=2048):
    model.eval(); pf, pp = [], []
    for i in range(0, len(X), bs):
        xb = onehot(X[i:i + bs]).cuda()
        f, p = model.logits_parts(xb)
        pf.append(0.5 * (torch.sigmoid(f) + torch.sigmoid(model(rc(xb))[0])).cpu())
        pp.append(p.cpu())
    model.train()
    return torch.cat(pf).numpy(), torch.cat(pp).numpy()


def train_cnn(seed, Xtr, ytr, Xva, yva):
    torch.manual_seed(seed); np.random.seed(seed)
    model = ShallowCNN().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR_CNN, weight_decay=WD_CNN)
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(seed)
    tri = rng.permutation(len(Xtr))
    for ep in range(EPOCHS_CNN):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(Xtr[bi]).cuda(); yb = torch.from_numpy(ytr[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        auc = fast_auc(yva, predict_cnn(model, Xva))
        if auc > best:
            best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE_CNN: break
    model.load_state_dict(best_state)
    return model, best


def seed_motifs_for_rows(rows):  # exp-39 seeding: top-64 JASPAR by mean max log-odds on 1000 rows
    sub = rows[np.random.default_rng(0).choice(len(rows), size=min(1000, len(rows)), replace=False)]
    xs = onehot(sub)
    scoring = {}
    with torch.no_grad():
        for k, pwm in cand.items():
            w = torch.from_numpy(np.log(np.clip(pwm, 1e-4, None) / 0.25).T).float()
            s = F.conv1d(xs, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)
            scoring[k] = float(s.max(dim=2).values.mean())
    top = sorted(scoring, key=scoring.get, reverse=True)[:N_SEEDED]
    return top, torch.from_numpy(np.stack([np.log(np.clip(cand[k], 1e-4, None) / 0.25).T for k in top])).float()


def train_cim(seed, seed_logodds, Xtr, ytr, Xva, yva):
    torch.manual_seed(seed); np.random.seed(seed)
    model = CIM(seed_logodds).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    tri = np.arange(len(Xtr))
    rng = np.random.default_rng(seed)
    best, best_state, patience = -1, None, 0
    for ep in range(EPOCHS_CIM):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(Xtr[bi]).cuda(); yb = torch.from_numpy(ytr[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model.logits_parts(xb)[0], yb) \
                + 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        pv, _ = predict_cim(model, Xva)
        auc = fast_auc(yva, pv)
        if auc > best:
            best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE_CIM: break
    model.load_state_dict(best_state)
    return model, best


def corr0(a, b):  # nan-safe correlation (constant pair term -> 0)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------- cells ----------
CELLS = []
for pname, _, _ in PAIRS:
    for g in SPACINGS:
        CELLS.append((pname, "spacing", g))
for pname, _, _ in PAIRS:
    CELLS.append((pname, "presence", 10))
if SMOKE:
    CELLS = [(PAIRS[0][0], "spacing", 5), (PAIRS[0][0], "spacing", 50), (PAIRS[0][0], "presence", 10)]

ROWS = []
SEEDS_CACHE = {}
for ci, (pname, arm, g) in enumerate(CELLS):
    tc = time.time()
    rng = np.random.default_rng(1000 + ci)
    ca, cb, acc_a, acc_b = CONSENSUS[pname]
    Xtr, ytr = plant_pair(BG["train"], ca, cb, g, rng, presence=(arm == "presence"))
    Xva, yva = plant_pair(BG["val"], ca, cb, g, rng, presence=(arm == "presence"))
    Xte, yte = plant_pair(BG["test"], ca, cb, g, rng, presence=(arm == "presence"))
    # paired composition diagnostic (run-22 gate-a analogue, reported not gated)
    comp = kmer_freq_comp(Xte)
    Np = len(yte) // 2
    compdiff = float(np.abs(comp[:Np] - comp[Np:]).mean())
    cell = {"exp": 49, "pair": pname, "arm": arm, "gap": g, "smoke": SMOKE,
            "background": BIO_BG, "n_train_pairs": NTR, "n_test_pairs": NTEST,
            "motifs": {"A": acc_a, "B": acc_b, "consensus_A": ca, "consensus_B": cb,
                       "width_A": len(ca), "width_B": len(cb)},
            "paired_13mer_composition_mean_absdiff": compdiff, "seeds": {}}
    if pname not in SEEDS_CACHE:  # seed motifs once per pair, from its spacing g=10 training rows
        Xs, ys = plant_pair(BG["train"], ca, cb, 10, np.random.default_rng(777))
        SEEDS_CACHE[pname] = seed_motifs_for_rows(Xs)
    seed_ids, seed_logodds = SEEDS_CACHE[pname]
    cell["seed_jaspar_ids_first8"] = seed_ids[:8]
    cell["seed_jaspar_ids_full"] = seed_ids
    pfull, pabl, ppair = {}, {}, {}
    for sd in SEEDS:
        cm, vauc_c = train_cim(sd, seed_logodds, Xtr, ytr, Xva, yva)
        pf, pp = predict_cim(cm, Xte)
        # pair-ablated predictions: same model, pair term zeroed
        cm.eval()
        with torch.no_grad():
            pabl_l = []
            for i in range(0, len(Xte), 2048):
                xb = onehot(Xte[i:i + 2048]).cuda()
                z = cm.features(xb)
                lin = cm.bias + z @ cm.w
                pabl_l.append(0.5 * (torch.sigmoid(lin) + torch.sigmoid(cm.bias + cm.features(rc(xb)) @ cm.w)).cpu())
            pabl_l = torch.cat(pabl_l).numpy()
        cc, vauc_s = train_cnn(sd, Xtr, ytr, Xva, yva)
        pcc = predict_cnn(cc, Xte)
        cell["seeds"][sd] = {
            "cim_val_auc": vauc_c, "cim_full_auc": fast_auc(yte, pf), "cim_ablated_auc": fast_auc(yte, pabl_l),
            "cim_pair_contribution": fast_auc(yte, pf) - fast_auc(yte, pabl_l),
            "cim_mean_abs_pairterm": float(np.abs(pp).mean()),
            "cim_pairterm_label_corr": corr0(pp, yte),
            "cnn_val_auc": vauc_s, "cnn_auc": fast_auc(yte, pcc)}
        pfull.setdefault("cim", []).append(pf); pabl.setdefault("cim", []).append(pabl_l)
        pfull.setdefault("cnn", []).append(pcc)
        ppair.setdefault("cim", []).append(pp)
        del cm, cc
    # 2-seed ensemble metrics (run-22 protocol: average probabilities across seeds)
    ef, ea, ec = [np.mean(v, axis=0) for v in (pfull["cim"], pabl["cim"], pfull["cnn"])]
    ep = np.mean(ppair["cim"], axis=0)
    cell["ens"] = {"cim_full_auc": fast_auc(yte, ef), "cim_ablated_auc": fast_auc(yte, ea),
                   "cim_pair_contribution": fast_auc(yte, ef) - fast_auc(yte, ea),
                   "cnn_auc": fast_auc(yte, ec),
                   "cim_mean_abs_pairterm": float(np.abs(ep).mean()),
                   "cim_pairterm_label_corr": corr0(ep, yte)}
    # keep test predictions for the bootstrap (ensemble), plus labels per cell
    if arm == "spacing":
        cell["_cache"] = (yte.copy(), ef.copy(), ea.copy())
    ROWS.append(cell)
    jdump({k: v for k, v in cell.items() if not k.startswith("_")}, "res.json")
    fn = f"{PFX}exp49_{pname}_{'spacing' if arm == 'spacing' else 'presence'}_g{g}.json"
    api.upload_file(path_or_fileobj="res.json", path_in_repo=fn, repo_id=RUNS_REPO,
                    repo_type="dataset", commit_message=f"exp49 cell {pname} {arm} g{g}")
    print(f"[{time.time()-T0:.0f}s] {pname} {arm} g{g}: CIM full {cell['ens']['cim_full_auc']:.3f} "
          f"abl {cell['ens']['cim_ablated_auc']:.3f} contrib {cell['ens']['cim_pair_contribution']:+.4f} "
          f"| CNN {cell['ens']['cnn_auc']:.3f} | compdiff {compdiff:.5f} ({time.time()-tc:.0f}s)", flush=True)

# ---------- rule R1: contribution-vs-spacing slope, bootstrap over test pairs ----------
summary = {"exp": 49, "smoke": SMOKE, "background": BIO_BG, "b_boot": B_BOOT,
           "spacings": SPACINGS,
           "pairs": {p: {"A": CONSENSUS[p][2], "B": CONSENSUS[p][3],
                         "seed_jaspar_ids": SEEDS_CACHE[p][0]} for p, _, _ in PAIRS},
           "cells": [{k: v for k, v in c.items() if not k.startswith("_") and k != "seeds"}
                     for c in ROWS],
           "presence_gate": {c["pair"]: {"cnn_auc": c["ens"]["cnn_auc"],
                                         "cim_full_auc": c["ens"]["cim_full_auc"],
                                         "gate_ge_0.95": bool(c["ens"]["cnn_auc"] >= 0.95
                                                              and c["ens"]["cim_full_auc"] >= 0.95)}
                             for c in ROWS if c["arm"] == "presence"},
           "r1_rule": ("R1 pass = pair-term contribution differs across spacings with a bootstrap-positive "
                       "slope (B=2000, test-pair resampling within cells); H0 = the pair head cannot "
                       "represent spacing even when it is the only signal")}
def ols(x, cv):  # slope(s) of cv vs x; cv may be (n,) or (B, n)
    xm = x - x.mean()
    return (xm * (cv - np.mean(cv, axis=-1, keepdims=True))).sum(axis=-1) / (xm ** 2).sum()


sp_cells = [c for c in ROWS if c["arm"] == "spacing"]
slopes, pair_reps = {}, {}
brng = np.random.default_rng(0)
for pname, _, _ in PAIRS:
    pc = sorted([c for c in sp_cells if c["pair"] == pname], key=lambda c: c["gap"])
    if len(pc) < 2: continue
    gs = np.array([c["gap"] for c in pc], dtype=float)
    yte_c, ef_c, ea_c = zip(*[c["_cache"] for c in pc])
    base = np.array([c["ens"]["cim_pair_contribution"] for c in pc])
    nps = [len(y) // 2 for y in yte_c]
    reps = []
    for b in range(B_BOOT):
        contribs = []
        for k in range(len(pc)):
            y, f_, a_ = yte_c[k], ef_c[k], ea_c[k]
            ix = brng.integers(0, nps[k], nps[k])
            jj = np.r_[ix, ix + nps[k]]
            yy = y[jj]
            if yy.min() == yy.max(): continue
            contribs.append(fast_auc(yy, f_[jj]) - fast_auc(yy, a_[jj]))
        if len(contribs) == len(pc):
            reps.append(contribs)
    reps = np.array(reps)  # (B, n_spacings)
    pair_reps[pname] = reps
    s_point = float(ols(gs, base))
    s_rep = ols(gs, reps)
    slopes[pname] = {"spacings": gs.tolist(), "contributions_point": base.tolist(),
                     "slope_point": s_point,
                     "slope_boot_lo": float(np.percentile(s_rep, 2.5)),
                     "slope_boot_hi": float(np.percentile(s_rep, 97.5)),
                     "r1_pass": bool(s_point > 0 and float(np.percentile(s_rep, 2.5)) > 0),
                     "n_valid_reps": int(len(reps))}
summary["r1_slopes_per_pair"] = slopes
if len(pair_reps) == len(PAIRS):  # pooled slope over the shared spacing grid
    gs = np.array(SPACINGS, dtype=float)
    base = np.array([np.mean([slopes[p]["contributions_point"][slopes[p]["spacings"].index(g)]
                             for p in slopes]) for g in SPACINGS])
    m = min(a.shape[0] for a in pair_reps.values())
    pooled = np.mean([a[:m] for a in pair_reps.values()], axis=0)  # (m, n_spacings)
    s_point = float(ols(gs, base))
    s_rep = ols(gs, pooled)
    summary["r1_pooled"] = {"spacings": SPACINGS, "contributions_point": base.tolist(),
                            "slope_point": s_point,
                            "slope_boot_lo": float(np.percentile(s_rep, 2.5)),
                            "slope_boot_hi": float(np.percentile(s_rep, 97.5)),
                            "r1_pass": bool(s_point > 0 and float(np.percentile(s_rep, 2.5)) > 0)}
jdump(summary, "summary.json")
api.upload_file(path_or_fileobj="summary.json", path_in_repo=f"{PFX}exp49_summary.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message="exp49 summary")
print(json.dumps({k: v for k, v in summary.items() if k != "cells"}, indent=1), flush=True)
print("DONE", flush=True)
