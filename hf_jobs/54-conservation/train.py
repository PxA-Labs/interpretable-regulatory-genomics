"""Experiment 54 (conservation-conditional evaluation).

Precommitted design and rules: docs/research/exp54_63_plans.md #54. This script trains and reports;
the aggregate verdict (R1/R2 across biosamples) is applied after all runs land.

Question: does any model's composition-controlled signal live in conserved bases?
Arms (per biosample, seeds 0/1/2):
  A (orig):   ShallowCNN + CIM retrained on the original sequences (repo protocols).
  B (masked): ShallowCNN + CIM retrained on sequences whose top-conservation decile of bases
              (per window, the 100 highest-phyloP bases of the 1 kb window) is replaced by a
              composition-preserving permutation of those bases within the window (exact base
              multiset per window preserved, so the GC/CpG matched subsets are unchanged).
R1 (per seed + seed-mean): masked-arm matched AUROC drop = AUROC_A - AUROC_B on the matched test
  set, paired window bootstrap (2000 draws). Drop with CI excluding 0 => models use conserved
  signal. R2 (reported): matched AUROC by conservation tercile per model (ShallowCNN/CIM/XGB6).
Attach: mean phyloP per test window (1 kb) and mean phyloP over the model's top-scoring 200 bp.

Per-base phyloP: test windows come from the cache (PxALabs/irg-conservation-phylop,
perbase_p100_test.npy, row order = test_windows_keys.parquet); train/val windows are fetched fresh
from the pinned UCSC bigWig (protocol_25a.json: hg38.phyloP100way.bw, 9,870,053,206 bytes,
Last-Modified Fri, 08 May 2015 22:37:42 GMT - verified 2026-12-23; size re-checked in-job, abort
on mismatch). Fetched values are cross-checked against the cache summaries before use.

Deviation from published training protocols (reported): epoch budgets are reduced (ShallowCNN
40 epochs / patience 6; CIM 20 epochs / patience 4 vs exp 39's 30/5) to fit the compute estimate;
both arms use identical budgets so the A-vs-B comparison is internally valid, but absolute AUROCs
are not comparable to exp 39/42 numbers.

Usage: python train.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878   LIMIT: optional per-split row cap (smoke only)
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/cons
(PxALabs/irg-conservation-phylop), /input/jaspar (PxALabs/irg-jaspar2024).
Outputs: exp54_{bio}.json -> PxALabs/irg-cim-runs; per-window attach parquet -> PxALabs/irg-cim-runs;
seed-0 models of both arms -> PxALabs/irg-cim-models as {bio}_exp54_{arm}_{model}_seed0.safetensors.
"""
import json, os, subprocess, sys, time, urllib.request
from multiprocessing import Pool

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas",
                    "numpy<2", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors",
                    "pyBigWig"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb
import pyBigWig

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert bio in ("tcell", "k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
api = HfApi(token=tokn)
SEEDS = [0, 1, 2]
N_MOTIFS, WIDTH, N_SEEDED, RANK = 128, 19, 64, 8
CNN_EPOCHS, CNN_PAT, CIM_EPOCHS, CIM_PAT, BATCH = (40, 6, 20, 4, 256) if not SMOKE else (3, 2, 2, 1, 256)
BW_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phyloP100way/hg38.phyloP100way.bw"
BW_BYTES = 9870053206  # protocol_25a.json, verified 2026-12-23


def jdump(o, p):
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1)


def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = len(s)
        c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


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
    n1 = y.sum()
    n0 = len(y) - n1
    rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- data ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i

d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
seqs = d.sequence.tolist()
Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
gc = d.gc.values.astype(np.float32)
oe = cpg_oe(seqs)
MK = matched_mask(gc[te], oe[te], Y[te])
yte = Y[te]
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)

# ---------- per-base phyloP ----------
t0 = time.time()
keys = pd.read_parquet("/input/cons/test_windows_keys.parquet")
key2row = {k: i for i, k in enumerate(keys.key.values)}
cache_base = np.load("/input/cons/perbase_p100_test.npy")  # (27322, 1000) f16
cache_summ = pd.read_parquet("/input/cons/windows_phylop100.parquet")
summ_mean = dict(zip(cache_summ.key.values, cache_summ.mean_all.values))

BWP = "/tmp/phyloP100.bw"
if not os.path.exists(BWP):
    req = urllib.request.Request(BW_URL, method="HEAD")
    with urllib.request.urlopen(req) as h:
        clen = int(h.headers["Content-Length"])
        lm = h.headers["Last-Modified"]
    assert clen == BW_BYTES, f"bigWig size changed: {clen} != {BW_BYTES} (pin re-check needed)"
    print(f"bigWig pin ok ({clen} bytes, {lm}), downloading...", flush=True)
    urllib.request.urlretrieve(BW_URL, BWP)
print("bigWig ready", f"{time.time()-t0:.0f}s", flush=True)

N = len(d)
PB = np.full((N, 1000), np.nan, dtype=np.float16)
wk = (d.chrom + ":" + d.start.astype(str) + "-" + d.end.astype(str)).values
test_rows_cache = np.array([key2row[k] if k in key2row else -1 for k in wk])
have_cache = test_rows_cache >= 0
PB[have_cache] = cache_base[test_rows_cache[have_cache]]

_chroms, _starts, _ends = d.chrom.values, d.start.values, d.end.values
BW_G = {}


def _init():
    BW_G["bw"] = pyBigWig.open(BWP)


def _fetch(args):
    i = args
    v = BW_G["bw"].values(str(_chroms[i]), int(_starts[i]), int(_ends[i]))
    return i, np.array(v, dtype=np.float16)


todo = np.where(~have_cache & (_chroms != "chrM"))[0]  # cache covers test; fetch train/val fresh
if "chrM" in set(_chroms):
    print("chrM windows have no phyloP; left NaN and never masked", flush=True)
print(f"fetching per-base phyloP for {len(todo)} train/val windows...", flush=True)
t0 = time.time()
with Pool(min(os.cpu_count() or 1, 8), initializer=_init) as pool:
    for n_done, (i, v) in enumerate(pool.imap_unordered(_fetch, list(todo), chunksize=64), 1):
        PB[i] = v
        if n_done % 5000 == 0:
            print(f"  {n_done}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)
print(f"phyloP fetched in {time.time()-t0:.0f}s", flush=True)

# cross-check vs cache summaries (mean_all over the 1 kb window, NaN-safe: the cache has 206
# all-NaN rows for unmappable windows, which are excluded from the check and never masked)
ck = te & have_cache
ck_rows = np.random.default_rng(0).choice(np.where(ck)[0], size=min(2000, int(ck.sum())), replace=False)
with np.errstate(invalid="ignore"):
    mine = np.nanmean(PB[ck_rows].astype(np.float32), axis=1)
    ref = np.array([summ_mean[wk[i]] for i in ck_rows])
ok = np.isfinite(mine) & np.isfinite(ref)
assert ok.sum() >= min(100, len(ck_rows)), f"too few finite cross-check pairs ({ok.sum()})"
med_diff = float(np.median(np.abs(mine[ok] - ref[ok])))
print(f"cross-check vs cache mean_all on {ok.sum()}/{len(ck_rows)} finite test windows: "
      f"median |diff| = {med_diff:.4f} ({(~ok).sum()} all-NaN windows skipped)", flush=True)
assert med_diff < 0.05, f"per-base phyloP disagrees with the cache (median |diff| {med_diff:.4f})"

# ---------- composition-preserving masking (arm B) ----------
PMASK = int(0.10 * 1000)  # top-conservation decile of bases = 100 bases per window
XIB = XI.copy()
n_masked, rng_mask = [], np.random.default_rng(54)
pb32 = PB.astype(np.float32)
for i in range(N):
    v = pb32[i]
    bad = np.isnan(v)
    if bad.all():
        n_masked.append(0)
        continue
    vv = np.where(bad, -np.inf, v)  # unmapped bases are never masked
    perm = rng_mask.permutation(1000)  # seeded tie-break
    order = perm[np.argsort(-vv[perm], kind="stable")][:PMASK]
    m = order[~np.isneginf(vv[order])]
    if len(m) == 0:
        n_masked.append(0)
        continue
    b = XI[i][m]
    XIB[i][m] = b[rng_mask.permutation(len(m))]  # composition-preserving: permute the masked bases
    n_masked.append(len(m))
n_masked = np.array(n_masked)
print(f"masked bases per window: mean {n_masked.mean():.1f}, min {n_masked.min()}, max {n_masked.max()}", flush=True)
assert np.all([(np.bincount(XI[i]) == np.bincount(XIB[i])).all() for i in np.random.default_rng(1).choice(N, 200, replace=False)]), "masking changed composition"
print("composition check (200 random windows): base counts identical", flush=True)

# ---------- models ----------
OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x):
    return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class ShallowCNN(nn.Module):
    def __init__(self, nf=128):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, 15, padding=7)
        self.fc = nn.Linear(nf, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return self.fc(h).squeeze(-1)


def parse_meme(path):
    motifs, cur, rows, width = {}, None, [], 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("MOTIF "):
                cur = line.split()[1]
                rows = []
            elif line.startswith("letter-probability matrix"):
                width = int(line.split("w=")[1].split()[0])
            elif cur and line.strip() and not line.startswith("MOTIF") and not line.startswith("letter"):
                parts = line.split()
                if len(parts) == 4:
                    try:
                        rows.append([float(x) for x in parts])
                    except ValueError:
                        pass
                    if len(rows) == width:
                        motifs[cur] = np.array(rows, dtype=np.float32)
                        cur = None
    return motifs


motifs = parse_meme("/input/jaspar/jaspar2024_core_vert_nr.meme")
assert len(motifs) > 100, f"MEME parse failed: {len(motifs)} motifs"
fits = {k: v for k, v in motifs.items() if v.shape[0] <= WIDTH}
print(f"JASPAR motifs: {len(motifs)} total, {len(fits)} with width <= {WIDTH}", flush=True)


def pad_to_width(pwm):
    w = pwm.shape[0]
    if w == WIDTH:
        return pwm
    out = np.full((WIDTH, 4), 0.25, dtype=np.float32)
    out[(WIDTH - w) // 2:(WIDTH - w) // 2 + w] = pwm
    return out


cand = {k: pad_to_width(v) for k, v in fits.items()}


def pick_seeds(xidx, tr_mask, seed):
    """Exp-39 rule: top N_SEEDED motifs by mean max log-odds score on a train subsample."""
    sub = np.random.default_rng(0).choice(np.where(tr_mask)[0], size=min(1000, tr_mask.sum()), replace=False)
    xs = onehot(xidx[sub])
    scoring = {}
    with torch.no_grad():
        for k, pwm in cand.items():
            w = torch.from_numpy(np.log(np.clip(pwm, 1e-4, None) / 0.25).T).float()
            s = F.conv1d(xs, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)
            scoring[k] = float(s.max(dim=2).values.mean())
    top = sorted(scoring, key=scoring.get, reverse=True)[:N_SEEDED]
    lodds = torch.from_numpy(np.stack([np.log(np.clip(cand[k], 1e-4, None) / 0.25).T for k in top])).float()
    return top, lodds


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
        lin = z @ self.w
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)
        return self.bias + lin + pair


@torch.no_grad()
def predict(model, X, idx_np, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(X[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train()
    return torch.cat(out).numpy()


def train_generic(model, X, seed, epochs, patience, lr, wd, anchor=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    tr_idx = np.where(tr)[0]
    va_idx = np.where(va)[0]
    best, best_state, pat = -1, None, 0
    rng = np.random.default_rng(seed)

    def anchor_loss():
        if not anchor:
            return 0.0
        return 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()

    for ep in range(epochs):
        rng.shuffle(tr_idx)
        for i in range(0, len(tr_idx), BATCH):
            bi = tr_idx[i:i + BATCH]
            xb = onehot(X[bi]).cuda()
            yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb) + anchor_loss()
            opt.zero_grad()
            loss.backward()
            opt.step()
        pv = predict(model, X, va_idx)
        auc = fast_auc(Y[va_idx], pv)
        if auc > best:
            best, pat = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= patience:
                break
    model.load_state_dict(best_state)
    return best, best_state


results = {"biosample": bio, "smoke": SMOKE, "epochs_budget": {"cnn": CNN_EPOCHS, "cim": CIM_EPOCHS},
           "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched": int(MK.sum())},
           "masked_bases_per_window": {"mean": float(n_masked.mean()), "min": int(n_masked.min()), "max": int(n_masked.max())},
           "arms": {}}
te_idx = np.where(te)[0]

for arm, X in (("A", XI), ("B", XIB)):
    armres = {"cnn": {}, "cim": {}}
    for seed in SEEDS:
        t0 = time.time()
        val, state = train_generic(ShallowCNN(), X, seed, CNN_EPOCHS, CNN_PAT, 1e-3, 0.01)
        model = ShallowCNN().cuda()
        model.load_state_dict(state)
        pte = predict(model, X, te_idx)
        armres["cnn"][seed] = {"val_auc": val, "matched_auc": fast_auc(yte[MK], pte[MK]),
                                "full_auc": fast_auc(yte, pte), "state": state}
        print(f"arm {arm} cnn seed {seed}: val {val:.4f} matched {armres['cnn'][seed]['matched_auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    for seed in SEEDS:
        t0 = time.time()
        seed_ids, seed_lodds = pick_seeds(X, tr, seed)
        val, state = train_generic(CIM(seed_lodds), X, seed, CIM_EPOCHS, CIM_PAT, 3e-3, 1e-4, anchor=True)
        model = CIM(seed_lodds).cuda()
        model.load_state_dict(state)
        pte = predict(model, X, te_idx)
        armres["cim"][seed] = {"val_auc": val, "matched_auc": fast_auc(yte[MK], pte[MK]),
                                "full_auc": fast_auc(yte, pte), "state": state, "seed_ids": seed_ids,
                                "seed_lodds": seed_lodds.cpu()}
        print(f"arm {arm} cim seed {seed}: val {val:.4f} matched {armres['cim'][seed]['matched_auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    results["arms"][arm] = armres

# seed-mean matched AUROCs + R1 paired bootstrap (A - B drop), per model
def seedmean_pred(armres, m, X):
    ps = []
    for seed in SEEDS:
        if m == "cnn":
            model = ShallowCNN().cuda()
        else:
            model = CIM(armres["cim"][seed]["seed_lodds"]).cuda()
        model.load_state_dict(armres[m][seed]["state"])
        ps.append(predict(model, X, te_idx))
        del model
        torch.cuda.empty_cache()
    return np.mean(ps, axis=0)


r1 = {}
for m in ("cnn", "cim"):
    pa = seedmean_pred(results["arms"]["A"], m, XI)
    pb_ = seedmean_pred(results["arms"]["B"], m, XIB)
    auc_a, auc_b = fast_auc(yte[MK], pa[MK]), fast_auc(yte[MK], pb_[MK])
    per_seed = {s: {"A": results["arms"]["A"][m][s]["matched_auc"], "B": results["arms"]["B"][m][s]["matched_auc"]} for s in SEEDS}
    y, a, b = yte[MK], pa[MK], pb_[MK]
    brng = np.random.default_rng(0)
    n = len(y)
    gaps = []
    for _ in range(2000):
        ix = brng.integers(0, n, n)
        yy = y[ix]
        if yy.min() == yy.max():
            continue
        gaps.append(fast_auc(yy, a[ix]) - fast_auc(yy, b[ix]))
    gaps = np.array(gaps)
    r1[m] = {"seedmean_auc_A": auc_a, "seedmean_auc_B": auc_b,
             "drop_point": float(auc_a - auc_b),
             "drop_lo": float(np.percentile(gaps, 2.5)), "drop_hi": float(np.percentile(gaps, 97.5)),
             "per_seed": per_seed}
    print(f"R1 {m}: A {auc_a:.4f} B {auc_b:.4f} drop {auc_a-auc_b:+.4f} [{r1[m]['drop_lo']:+.4f}, {r1[m]['drop_hi']:+.4f}]", flush=True)
results["r1_drop"] = r1

# ---------- XGB6 (arm A, tuned 24-trial search) for tercile stratification ----------
def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64)
        n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]
            ok &= seg < 4
            idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


t0 = time.time()
KM = kmer_features(XI)
NT = 4 if SMOKE else 24
dtr = xgb.QuantileDMatrix(KM[tr], Y[tr], max_bin=128)
dva = xgb.QuantileDMatrix(KM[va], Y[va], ref=dtr, max_bin=128)
dte = xgb.QuantileDMatrix(KM[te], ref=dtr, max_bin=128)
srng = np.random.default_rng(2301)
best = (-1, None, None)


def loguni(rg, lo, hi):
    return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))


for i in range(NT):
    c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
         "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
         "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
         "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
    if bst.best_score > best[0]:
        best = (float(bst.best_score), i, bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)))
px = best[2]
print(f"xgb6 (arm A): val {best[0]:.4f} trial {best[1]} ({time.time()-t0:.0f}s)", flush=True)
results["xgb6_armA"] = {"val_auc": best[0], "full_auc": fast_auc(yte, px), "matched_auc": fast_auc(yte[MK], px[MK])}
del KM

# ---------- R2: terciles of window mean phyloP + per-model AUROC ----------
mp = np.nanmean(pb32[te], axis=1)
mp = np.where(np.isnan(mp), -20.0, mp)  # windows with no phyloP (unmappable) treated as lowest
mk_idx = np.where(MK)[0]
cuts = np.quantile(mp[mk_idx], [1 / 3, 2 / 3])
terc = np.digitize(mp, cuts)  # 0,1,2 over the matched subset
pa_cnn = seedmean_pred(results["arms"]["A"], "cnn", XI)
pa_cim = seedmean_pred(results["arms"]["A"], "cim", XI)
pb_cnn = seedmean_pred(results["arms"]["B"], "cnn", XIB)
pb_cim = seedmean_pred(results["arms"]["B"], "cim", XIB)
r2 = {"tercile_cuts": [float(c) for c in cuts], "n_per_tercile": {str(t): int(((terc == t) & MK).sum()) for t in (0, 1, 2)}}
for name, pp in (("cnn_A", pa_cnn), ("cim_A", pa_cim), ("xgb6_A", px),
                 ("cnn_B", pb_cnn), ("cim_B", pb_cim)):
    r2[name] = {}
    for t in (0, 1, 2):
        sel = mk_idx[terc[mk_idx] == t]
        r2[name][f"tercile{t}"] = fast_auc(yte[sel], pp[sel])
    print(f"R2 {name}: " + " ".join(f"T{t}={r2[name][f'tercile{t}']:.4f}" for t in (0, 1, 2)), flush=True)
results["r2_tercile"] = r2

# ---------- attach: mean phyloP + top-scoring-200bp mean phyloP per model (arm A, seed 0) ----------
attach = d[["chrom", "start", "end", "split", "label_binary"]].copy()
mean_phylop_full = np.full(len(d), np.nan, dtype=np.float32)
mean_phylop_full[np.where(te)[0]] = mp.astype(np.float32)  # mp is test-only
attach["mean_phylop"] = mean_phylop_full
te_rows = np.where(te)[0]
cnn0 = ShallowCNN().cuda()
cnn0.load_state_dict(results["arms"]["A"]["cnn"][0]["state"])
cim0 = CIM(results["arms"]["A"]["cim"][0]["seed_lodds"]).cuda()
cim0.load_state_dict(results["arms"]["A"]["cim"][0]["state"])


@torch.no_grad()
def pos_scores(model, kind, X, rows, bs=1024):
    out = []
    for i in range(0, len(rows), bs):
        xb = onehot(X[rows[i:i + bs]]).cuda()
        if kind == "cnn":
            s = model.conv(xb)
            h = F.relu(torch.maximum(s, model.conv(rc(xb)).flip(dims=[2])))  # (B, F, L)
            out.append(h.max(dim=1).values.cpu().numpy())
        else:
            s = model.motif(xb)
            s = torch.maximum(s, model.motif(rc(xb)).flip(dims=[2]))
            out.append(s.max(dim=1).values.cpu().numpy())
    return np.concatenate(out)


def top200_mean_phylop(posc, rows):
    """Mean phyloP over the 200 bp block with the highest mean model score, per window."""
    c = np.cumsum(np.concatenate([np.zeros((len(rows), 1)), posc], axis=1), axis=1)
    k = 200
    sums = c[:, k:] - c[:, :-k]  # (B, 801) block sums
    best_off = sums.argmax(axis=1)
    out = np.zeros(len(rows), dtype=np.float32)
    for j, (row, off) in enumerate(zip(rows, best_off)):
        v = pb32[row, off:off + k]
        out[j] = np.nanmean(v) if not np.isnan(v).all() else -20.0
    return out


attach["cnn_top200_mean_phylop"] = np.float32(np.nan)
attach["cim_top200_mean_phylop"] = np.float32(np.nan)
cnn200 = top200_mean_phylop(pos_scores(cnn0, "cnn", XI, te_rows), te_rows)
cim200 = top200_mean_phylop(pos_scores(cim0, "cim", XI, te_rows), te_rows)
attach.iloc[te_rows, attach.columns.get_loc("cnn_top200_mean_phylop")] = cnn200
attach.iloc[te_rows, attach.columns.get_loc("cim_top200_mean_phylop")] = cim200
results["attach_summary"] = {
    "mean_phylop_matched": {"pos": float(np.mean(mp[mk_idx][yte[mk_idx] == 1])),
                             "neg": float(np.mean(mp[mk_idx][yte[mk_idx] == 0]))},
    "cnn_top200_mean_phylop_matched_pos": float(np.mean(cnn200[yte == 1])),
    "cim_top200_mean_phylop_matched_pos": float(np.mean(cim200[yte == 1])),
}

# ---------- upload ----------
for arm in ("A", "B"):
    for m in ("cnn", "cim"):
        for seed in SEEDS:
            del results["arms"][arm][m][seed]["state"]
            results["arms"][arm][m][seed].pop("seed_lodds", None)
jdump(results, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp54_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp54 {bio} results" + (" (smoke)" if SMOKE else ""))
attach.to_parquet("attach.parquet", index=False)
api.upload_file(path_or_fileobj="attach.parquet", path_in_repo=f"{PFX}{bio}_exp54_cons_attach.parquet",
                 repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp54 {bio} attach" + (" (smoke)" if SMOKE else ""))
if not SMOKE:  # seed-0 models of both arms (novel artifacts; arm A replicates published protocols)
    save_file({k: v.contiguous() for k, v in cnn0.state_dict().items()}, "m.safetensors")
    api.upload_file(path_or_fileobj="m.safetensors", path_in_repo=f"{bio}_exp54_A_cnn_seed0.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp54 {bio} arm A cnn")
    save_file({k: v.contiguous() for k, v in cim0.state_dict().items()}, "m.safetensors")
    api.upload_file(path_or_fileobj="m.safetensors", path_in_repo=f"{bio}_exp54_A_cim_seed0.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp54 {bio} arm A cim")
    jdump({"seed_jaspar_ids": results["arms"]["A"]["cim"][0]["seed_ids"], "biosample": bio,
           "arm": "A", "n_motifs": N_MOTIFS, "width": WIDTH, "rank": RANK}, "meta.json")
    api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{bio}_exp54_A_cim_seed0_meta.json",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp54 {bio} arm A cim meta")
print(json.dumps({k: v for k, v in results.items() if k != "arms"}, indent=1), flush=True)
print("DONE", flush=True)
