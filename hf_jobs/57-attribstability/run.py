"""Experiment 57 (attribution stability across seeds).

Precommitted design and rules: docs/research/exp54_63_plans.md #57. This script reports per
biosample; the aggregate verdict (R1 in >= 2 of 3 biosamples) is applied after all runs.

Question: how stable are interpretations across seeds for post-hoc vs by-construction methods?
- CNN (post-hoc): per-window gradient x input attribution maps on the matched test set for
  ShallowCNN seeds 0/1/2 (PxALabs/irg-cnn-baselines, the notebook-07 architecture). The attributed
  function is the model's actual prediction, the strand average p(x) = (sigma(f(x)) + sigma(f(rc(x))))/2;
  the per-position attribution is the sum over the 4 one-hot channels of grad * input.
  Stability = Spearman correlation of the 1,000-length attribution vectors between seeds, per
  window, median over windows, for each seed pair.
- CIM (by construction): the exact per-motif linear contribution vector z_m * w_m (128 motifs) is
  deterministic given the weights (exp-39 fleet, PxALabs/irg-cim-models). Stability = overlap
  (|intersection|/10) of each window's top-10 motifs by |contribution| between seeds, median over
  windows, per seed pair.
R1: CIM top-10 overlap exceeds CNN attribution-vector median cross-seed Spearman by a
bootstrap-positive margin (window bootstrap, 1000 draws, paired) - reported per biosample.

Usage: python run.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878   LIMIT: optional per-split row cap (smoke only)
Input mounted read-only: /input/win (PxALabs/irg-lm-windows).
Weights are hf_hub_download-ed: PxALabs/irg-cnn-baselines, PxALabs/irg-cim-models.
Output: exp57_{bio}.json -> PxALabs/irg-cim-runs.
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
from huggingface_hub import HfApi, hf_hub_download
from scipy.stats import rankdata
from safetensors.torch import load_file

tokn = os.environ["HF_TOKEN"]
api = HfApi(token=tokn)
RUNS_REPO = "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert bio in ("tcell", "k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
SEEDS = [0, 1, 2]
PAIRS = [(0, 1), (0, 2), (1, 2)]
BOOT = 200 if SMOKE else 1000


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
te = d.split.values == "test"
Y = d.label_binary.values.astype(np.int64)
seqs = d.sequence.tolist()
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
gc = d.gc.values.astype(np.float32)
oe = cpg_oe(seqs)
MK = matched_mask(gc[te], oe[te], Y[te])
mrows = np.where(te)[0][MK]  # matched test window indices into d
print(bio, "matched test windows:", len(mrows), flush=True)


# ---------- models ----------
class ShallowCNN(nn.Module):  # PxALabs/irg-cnn-baselines model_def.py
    def __init__(self, n_filters=128, k=15):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        return self.fc(self.drop(F.relu(self.conv(x)).amax(-1))).squeeze(-1)


def rc_onehot(x):
    return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class CIM(nn.Module):  # src/models/motif_syntax.py
    def __init__(self, n_motifs=128, width=19, rank=8):
        super().__init__()
        self.motif = nn.Conv1d(4, n_motifs, width, bias=True)
        self.w = nn.Parameter(torch.zeros(n_motifs))
        self.a = nn.Parameter(torch.zeros(rank, n_motifs) * 0.01)
        self.bv = nn.Parameter(torch.zeros(rank, n_motifs) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    def features(self, x):
        s = self.motif(x)
        s_rc = self.motif(rc_onehot(x)).flip(dims=[2])
        s = torch.maximum(s, s_rc)
        mx = s.max(dim=2).values
        return (mx - s.mean(dim=2)) / (s.std(dim=2) + 1e-6)

    def forward(self, x):
        z = self.features(x)
        return self.bias + z @ self.w + ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)


OH = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


# ---------- CNN gradient x input attribution ----------
def gxi_attribution(model, X, rows, bs=256):
    """Attribution of p(x) = (sigmoid(f(x)) + sigmoid(f(rc(x))))/2 w.r.t. the one-hot input."""
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        xb = onehot(X[rows[i:i + bs]]).cuda().requires_grad_(True)
        p = 0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc_onehot(xb))))
        g = torch.autograd.grad(p.sum(), xb)[0]  # (B, 4, L)
        out.append((g * xb).sum(dim=1).detach().cpu().numpy())  # gradient x input, summed over channels
    return np.concatenate(out)  # (n_rows, L)


t0 = time.time()
ATTR = {}  # seed -> (n_matched, 1000)
for seed in SEEDS:
    w = hf_hub_download("PxALabs/irg-cnn-baselines", f"weights/{bio}/shallow_cnn/seed{seed}.safetensors", repo_type="model")
    m = ShallowCNN().cuda()
    m.load_state_dict(load_file(w))
    ATTR[seed] = gxi_attribution(m, XI, mrows)
    del m
    torch.cuda.empty_cache()
    print(f"CNN seed {seed}: attributions {ATTR[seed].shape} ({time.time()-t0:.0f}s)", flush=True)


def _rankaxis(a):
    """Ranks along axis=1 (ties averaged), for vectorised Spearman."""
    return rankdata(a, axis=1)


def cross_seed_spearman(a, b):
    """Per-window Spearman between two (n, L) attribution matrices."""
    ra, rb = _rankaxis(a), _rankaxis(b)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    return num / np.maximum(den, 1e-12)


CNN_SP = {}
for s1, s2 in PAIRS:
    sp = cross_seed_spearman(ATTR[s1], ATTR[s2])
    CNN_SP[(s1, s2)] = sp
    print(f"CNN seed pair ({s1},{s2}): median per-window Spearman {np.median(sp):.4f}", flush=True)

# ---------- CIM exact per-motif contributions ----------
CONTRIB = {}  # seed -> (n_matched, 128)
seed_names = {}
for seed in SEEDS:
    w = hf_hub_download("PxALabs/irg-cim-models", f"{bio}_full_seed{seed}.safetensors", repo_type="model")
    mj = hf_hub_download("PxALabs/irg-cim-models", f"{bio}_full_seed{seed}_meta.json", repo_type="model")
    meta = json.load(open(mj))
    seed_names[seed] = meta.get("seed_jaspar_ids", [])
    m = CIM(meta["n_motifs"], meta["width"], meta["rank"]).cuda()
    sd = load_file(w)
    sd.pop("seed_anchor", None)  # training-only anchor buffer; not needed for inference
    m.load_state_dict(sd)
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(mrows), 1024):
            xb = onehot(XI[mrows[i:i + 1024]]).cuda()
            z = m.features(xb)
            out.append((z * m.w).cpu())  # exact per-motif linear contributions
    CONTRIB[seed] = torch.cat(out).numpy()
    del m
    torch.cuda.empty_cache()
    print(f"CIM seed {seed}: contributions {CONTRIB[seed].shape} ({time.time()-t0:.0f}s)", flush=True)


def topk_sets(c, k=10):
    """Per-window top-k motif indices by |contribution|."""
    idx = np.argpartition(np.abs(c), -k, axis=1)[:, -k:]
    return idx


TOPS = {seed: topk_sets(CONTRIB[seed]) for seed in SEEDS}
CIM_OV = {}
for s1, s2 in PAIRS:
    ov = np.array([len(set(TOPS[s1][i]) & set(TOPS[s2][i])) / 10.0 for i in range(len(mrows))])
    CIM_OV[(s1, s2)] = ov
    print(f"CIM seed pair ({s1},{s2}): median top-10 overlap {np.median(ov):.4f}", flush=True)

# ---------- R1: CIM overlap - CNN Spearman, paired window bootstrap ----------
cnn_med = float(np.median([np.median(CNN_SP[p]) for p in PAIRS]))
cim_med = float(np.median([np.median(CIM_OV[p]) for p in PAIRS]))
rng = np.random.default_rng(0)
n = len(mrows)
boot_d = []
for _ in range(BOOT):
    ix = rng.integers(0, n, n)
    b_cnn = np.median([np.median(CNN_SP[p][ix]) for p in PAIRS])
    b_cim = np.median([np.median(CIM_OV[p][ix]) for p in PAIRS])
    boot_d.append(b_cim - b_cnn)
boot_d = np.array(boot_d)
r1 = {"cim_median_overlap": cim_med, "cnn_median_spearman": cnn_med,
      "diff_point": cim_med - cnn_med,
      "diff_lo": float(np.percentile(boot_d, 2.5)), "diff_hi": float(np.percentile(boot_d, 97.5)),
      "bootstrap_positive": bool(np.percentile(boot_d, 2.5) > 0)}
print(f"R1 {bio}: CIM {cim_med:.4f} vs CNN {cnn_med:.4f}, diff {cim_med-cnn_med:+.4f} "
      f"[{r1['diff_lo']:+.4f}, {r1['diff_hi']:+.4f}] positive={r1['bootstrap_positive']}", flush=True)

res = {"biosample": bio, "smoke": SMOKE, "n_matched_test": int(len(mrows)),
       "cnn": {"per_pair_median_spearman": {f"{s1}-{s2}": float(np.median(CNN_SP[(s1, s2)])) for s1, s2 in PAIRS},
                "median_cross_seed_spearman": cnn_med,
                "mean_attribution_abs": float(np.mean([np.abs(ATTR[s]).mean() for s in SEEDS]))},
       "cim": {"per_pair_median_overlap": {f"{s1}-{s2}": float(np.median(CIM_OV[(s1, s2)])) for s1, s2 in PAIRS},
                "median_top10_overlap": cim_med},
       "r1": r1}
# named-motif check: do the seeded motifs dominate the top-10? (descriptive)
seed0_names = seed_names[0]
named_share = float(np.mean([np.mean([i < 64 for i in row]) for row in TOPS[0]]))
res["cim"]["share_of_top10_that_are_named_seeded_motifs"] = named_share

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp57_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp57 {bio}" + (" (smoke)" if SMOKE else ""))
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
