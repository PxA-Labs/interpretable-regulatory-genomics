"""Experiment 41 (mini multi-track): ShallowCNN trunk with single- vs multi-track supervision.

Precommitted design and rules: docs/research/minitrack_plan.md (sections 2-3; R1/R2/R4 are applied
by the aggregate step, this script only trains and reports).

Usage: python train.py BIOSAMPLE ARM [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878
  ARM:       single   = classification head only (control)
             multi    = classification head + 5 regression heads (MSE on standardised track labels)
             permuted = multi with track labels shuffled across windows within each split (R4, seed 0 only)
  LIMIT:     optional per-split row cap (smoke only; never for the full run)
Seeds 0/1/2 (permuted: seed 0 only, per the precommitted R4), batch 256, AdamW lr 1e-3 wd 0.01,
early stopping patience 8 on validation classification AUROC, at most 60 epochs.
Trunk: ShallowCNN convolution (128 filters, width 15) copied from hf_jobs/42-learningcurves/train_grid.py.
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/lab (PxALabs/irg-multitrack-labels).
Outputs: result JSONs -> PxALabs/irg-cim-runs as {bio}_{arm}_seed{n}.json; seed-0 model safetensors ->
PxALabs/irg-cim-models as {bio}_{arm}_seed0.safetensors.
"""
import json, os, subprocess, sys, time

bio, arm = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
assert arm in ("single", "multi", "permuted") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
BATCH, EPOCHS, PATIENCE, LR, WD, NF, KW = 256, 60, 8, 1e-3, 0.01, 128, 15
SEEDS = [0] if arm == "permuted" else [0, 1, 2]  # R4: permuted control is seed 0 only
TRACKS = ["dnase", "h3k4me3", "h3k4me1", "h3k27ac", "h3k27me3"]

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "pyarrow", "safetensors", "scipy", "scikit-learn"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata

api = HfApi(token=os.environ["HF_TOKEN"])


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i

d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
lab = pd.read_parquet(f"/input/lab/{'smoke_' if SMOKE else ''}{bio}_tracklabels.parquet")
if SMOKE:
    # labels.py's smoke file is already the balanced per-split subset; cap d with the identical rule
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
    EPOCHS, PATIENCE, SEEDS = 3, 2, [0]  # smoke only checks plumbing
assert len(d) == len(lab), f"window/label row mismatch: {len(d)} vs {len(lab)}"
for c in ("chrom", "start", "end", "split"):
    assert (d[c].values == lab[c].values).all(), f"window/label misalignment on {c}"
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
T = lab[[f"{t}_std" for t in TRACKS]].values.astype(np.float32)  # standardised track labels


def cpg_oe(ss):
    out = np.zeros(len(ss), dtype=np.float32)
    for i, s in enumerate(ss):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)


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


MK = matched_mask(gc[te], oe[te], Y[te]); yte = Y[te]
print(bio, arm, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


OH = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


# ---------- model: ShallowCNN trunk (train_grid.py) + heads ----------
class MultiTrackCNN(nn.Module):
    def __init__(self, ntracks):
        super().__init__()
        self.conv = nn.Conv1d(4, NF, KW, padding=KW // 2)  # ShallowCNN trunk
        self.fc = nn.Linear(NF, 1)                          # classification head
        self.reg = nn.Linear(NF, ntracks) if ntracks else None  # regression heads

    def features(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return h

    def forward(self, x):
        h = self.features(x)
        out = self.fc(h).squeeze(-1)
        reg = self.reg(h) if self.reg is not None else None
        return out, reg


@torch.no_grad()
def predict(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)[0]) + torch.sigmoid(model(rc(xb))[0])).cpu())
    model.train(); return torch.cat(out).numpy()


pfx = "smoke_" if SMOKE else ""
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    ntr = 0 if arm == "single" else len(TRACKS)
    model = MultiTrackCNN(ntr).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    Tt = T
    if arm == "permuted":  # R4: shuffle track-label ROWS across windows within each split (jointly, seed 0)
        Tt = T.copy()
        for sp in ("train", "val", "test"):
            m = np.where((d.split.values == sp))[0]
            Tt[m] = T[np.random.default_rng(0).permutation(m)]
    tri, vai = np.where(tr)[0], np.where(va)[0]
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(EPOCHS):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            logits, reg = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            if reg is not None:
                loss = loss + F.mse_loss(reg, torch.from_numpy(Tt[bi]).float().cuda())
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(model, vai)
        auc = fast_auc(Y[vai], pv)
        if auc > best:
            best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE: break
    model.load_state_dict(best_state)
    pte = predict(model, np.where(te)[0])
    full, matched = fast_auc(yte, pte), fast_auc(yte[MK], pte[MK])
    res = {"biosample": bio, "arm": arm, "seed": seed, "smoke": SMOKE,
           "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
           "val_auc": best, "full_auc": full, "matched_auc": matched,
           "full_minus_matched_gap": full - matched}
    jdump(res, "res.json")
    api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{pfx}{bio}_{arm}_seed{seed}.json",
                    repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp41 {bio} {arm} seed{seed}")
    if seed == 0:  # seed-0 models to the model repo
        save_file({k: v.contiguous() for k, v in best_state.items()}, "model.safetensors")
        api.upload_file(path_or_fileobj="model.safetensors", path_in_repo=f"{pfx}{bio}_{arm}_seed0.safetensors",
                        repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp41 {bio} {arm} seed0")
    print(f"{bio} {arm} seed{seed}: val {best:.4f} full {full:.4f} matched {matched:.4f} gap {full-matched:.4f} ({time.time()-t0:.0f}s)", flush=True)
print("DONE", flush=True)
