"""Experiment 60 (small-scale SSL): masked-base reconstruction pretraining of the ShallowCNN trunk.

Precommitted design and rules: docs/research/exp54_63_plans.md section 60. This script trains ONE
arm and reports; the paired R1/R2 verdict is applied by aggregate.py after all runs land
(it needs both arms' matched-set predictions, which this JSON carries).

Usage: python run.py BIOSAMPLE VARIANT SEED [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878
  VARIANT:   ssl      = trunk pretrained by masked-base reconstruction on the 100k unlabeled pool
             random   = random-init trunk (control; no pool is built or used)
             shuffled = trunk pretrained on 2-let-shuffled versions of the same pool (control)
  SEED:      0 | 1 | 2       LIMIT: optional per-split row cap (smoke only; never for the full run)

Unlabeled pool (100k windows, train chromosomes only; identical across variants and seeds,
built with rng(0); documented per the plan's "document the sampling"):
  A. this biosample's train-split negatives (the GC-matched background windows);
  B. the other two biosamples' train-split negatives (same mounted dataset, same train
     chromosomes; duplicates by (chrom,start,end) removed);
  C. same-chromosome 500+500 splice recombinants of A+B windows (real background sequence,
     one artificial junction at position 500) filling the pool to exactly 100k.
  A+B alone are ~53k distinct windows (heavy cross-biosample overlap), so C is needed to reach
  the plan's 100k without touching val/test chromosomes or any cCRE window.
  Pretraining data for `shuffled` = 2-let shuffles (exact dinucleotide counts preserved, Eulerian
  paths on the monomer de Bruijn graph as in run 14's k-let ladder at k=2) of the SAME pool,
  drawn with rng(0); this keeps GC and CpG o/e - the two matched composition axes - identical
  by construction while destroying motif syntax ("same k-mer composition" read as k=2).

Pretraining (ssl/shuffled only): trunk conv = ShallowCNN's (5 input channels: ACGT + MASK token,
128 filters, width 15); per-position reconstruction head (1x1 conv to 4 logits); 10% of positions
masked; cross-entropy on masked positions (N targets excluded); AdamW lr 1e-3 wd 0.01, batch 256,
<= 20 epochs, early stopping (patience 3) on masked-position accuracy over a fixed 5k held-out
slice of the pool. Classification then copies the pretrained conv's first 4 input channels into
the standard 4-channel ShallowCNN (mask-channel weights are unused at classification time, which
is exactly equivalent to zero mask input) and trains the usual protocol (lr 1e-3, wd 0.01,
batch 256, <= 60 epochs, patience 8 on validation AUROC, rc-flip augmentation).

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows, all three biosample parquets).
Outputs: result JSON -> PxALabs/irg-cim-runs as exp60_{bio}_{variant}_seed{n}.json (with
matched-test predictions for offline pairing); trunk conv safetensors ->
PxALabs/irg-cim-models as exp60_{bio}_{variant}_trunk_seed{n}.safetensors.
"""
import json, os, subprocess, sys, time

for _att in range(3):  # transient PyPI read timeouts happen on the cluster
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "pyarrow", "scipy", "safetensors"], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0: break
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio, variant, seed_s = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
SEED = int(seed_s)
assert variant in ("ssl", "random", "shuffled") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
BIOS = ["tcell", "k562", "gm12878"]
N_POOL = 100_000 if not SMOKE else 4_000          # plan: 100k unlabeled windows
MASK_RATE = 0.10                                    # plan: 10% masked bases
NF, KW = 128, 15                                    # ShallowCNN trunk (exp 41/42 template)
BATCH, LR, WD = 256, 1e-3, 0.01
P_EPOCHS, P_PAT, P_HOLD = (20, 3, 5000) if not SMOKE else (3, 1, 400)
C_EPOCHS, C_PAT = (60, 8) if not SMOKE else (3, 2)

api = HfApi(token=tokn)
torch.manual_seed(SEED); np.random.seed(SEED)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- data (classification benchmark; matched_mask/cpg_oe/fast_auc verbatim from templates) ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i

dfs = {b: pd.read_parquet(f"/input/win/{b}_gc_matched.parquet") for b in BIOS}
d = dfs[bio]
if SMOKE:  # cap per split, balanced
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
    N_POOL = min(N_POOL, 4000)
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])  # (N, L) uint8, 4=N


def cpg_oe(seqs_):
    out = np.zeros(len(seqs_), dtype=np.float32)
    for i, s in enumerate(seqs_):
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


OH5 = torch.eye(5)  # ACGT + MASK token


def onehot5(idx_np, mask_np=None):
    t = torch.from_numpy(idx_np.copy()).long()
    if mask_np is not None:
        t[mask_np] = 4
    return OH5[t].permute(0, 2, 1).float()  # (B, 5, L)


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


def rc5(x):  # reverse complement of a masked 5-channel one-hot (MASK channel is strand-agnostic)
    return x[:, [3, 2, 1, 0, 4], :].flip(dims=[2])


# ---------- unlabeled pool (only for pretraining arms) ----------
pool_info = None
pre_res = {"variant": variant}
convw, convb = None, None
if variant != "random":
    t0 = time.time()
    prng = np.random.default_rng(0)  # pool identical across variants/seeds (documented)
    a_df = d[(d.split.values == "train") & (d.label_binary.values == 0)][["chrom", "start", "end", "sequence"]]
    frames = [a_df]
    for b in BIOS:
        if b == bio: continue
        o = dfs[b]
        o = o[(o.split.values == "train") & (o.label_binary.values == 0)][["chrom", "start", "end", "sequence"]]
        frames.append(o)
    pool = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["chrom", "start", "end"])
    n_a = len(a_df)
    if SMOKE:  # smoke exercises the splice path too: cap the real windows below N_POOL
        pool = pool.iloc[:1000].reset_index(drop=True)
    n_ab = len(pool)
    # C: same-chromosome 500+500 splice recombinants of A+B windows to reach N_POOL
    need = max(0, N_POOL - n_ab)
    pool_seqs = pool.sequence.tolist(); pool_chroms = pool.chrom.tolist()
    if need:
        by_chrom = {}
        for i, c in enumerate(pool_chroms): by_chrom.setdefault(c, []).append(i)
        big = [c for c, ix in by_chrom.items() if len(ix) >= 2]
        rec = []
        for _ in range(need):
            c = big[int(prng.integers(0, len(big)))]
            ix = by_chrom[c]
            i = ix[int(prng.integers(0, len(ix)))]; j = ix[int(prng.integers(0, len(ix)))]
            while j == i: j = ix[int(prng.integers(0, len(ix)))]
            rec.append((c, pool_seqs[i][:500] + pool_seqs[j][500:]))
        rec_df = pd.DataFrame(rec, columns=["chrom", "sequence"])
        rec_df["start"], rec_df["end"] = -1, -1
        pool = pd.concat([pool[["chrom", "start", "end", "sequence"]], rec_df[["chrom", "start", "end", "sequence"]]], ignore_index=True)
    pool = pool.iloc[:N_POOL].reset_index(drop=True)
    pool_info = {"n_source_a_train_negs": int(n_a), "n_real_windows_used": int(n_ab),
                 "n_splice_recombinant": int(len(pool) - min(n_ab, N_POOL)), "n_pool": int(len(pool))}
    if variant == "shuffled":  # 2-let shuffles of the same pool, fixed rng(0)
        srng = np.random.default_rng(0)

        def klet2(seq):
            # exact dinucleotide-count-preserving shuffle: Eulerian path over the monomer
            # de Bruijn graph (edges = adjacent base pairs). N bases stay in place.
            out = list(seq); n = len(seq); i = 0
            while i < n:
                if seq[i] in "ACGT":
                    j = i
                    while j < n and seq[j] in "ACGT": j += 1
                    seg = seq[i:j]
                    if len(seg) >= 3:
                        adj = {}
                        for a, b in zip(seg[:-1], seg[1:]):
                            adj.setdefault(a, []).append(b)
                        for v in adj: srng.shuffle(adj[v])
                        indeg = {}
                        for v, ds in adj.items():
                            for t in ds: indeg[t] = indeg.get(t, 0) + 1
                        start = None
                        for v, ds in adj.items():
                            if len(ds) - indeg.get(v, 0) == 1: start = v; break
                        if start is None: start = next(iter(adj))
                        stack, path = [start], []
                        while stack:
                            v = stack[-1]
                            ds = adj.get(v)
                            if ds: stack.append(ds.pop())
                            else: path.append(stack.pop())
                        path.reverse()
                        out[i:j] = path
                    i = j
                else:
                    i += 1
            return "".join(out)

        t1 = time.time()
        pool.sequence = [klet2(s) for s in pool.sequence.tolist()]
        pool_info["shuffle_seconds"] = round(time.time() - t1, 1)
        # in-job check on a sample: dinucleotide counts and GC preserved, arrangement destroyed
        s0 = pool_seqs[:5]; s1 = pool.sequence.tolist()[:5]
        assert all(a.count("CG") == b.count("CG") and (a.count("G") + a.count("C")) == (b.count("G") + b.count("C")) for a, b in zip(s0, s1))
        pool_info["shuffle_position_overlap"] = float(np.mean([sum(x == y for x, y in zip(a, b)) / len(a) for a, b in zip(s0, s1)]))
    print("pool:", pool_info, f"({time.time()-t0:.0f}s)", flush=True)
    POOL_I = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in pool.sequence.tolist()])

    # ---------- masked-base reconstruction pretraining ----------
    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(5, NF, KW, padding=KW // 2)  # 5th channel = MASK token
            self.head = nn.Conv1d(NF, 4, 1)                     # per-position reconstruction head

        def feat(self, x):
            s = self.conv(x)
            s_rc = self.conv(rc5(x)).flip(dims=[2])
            return F.relu(torch.maximum(s, s_rc))

        def forward(self, x):
            return self.head(self.feat(x))  # (B, 4, L)

    torch.manual_seed(SEED)
    model = Trunk().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    perm = np.random.default_rng(0).permutation(len(POOL_I))
    ho = perm[:min(P_HOLD, len(perm) // 10)]            # fixed held-out slice (rng 0)
    ptr = np.setdiff1d(perm, ho)
    best_acc, best_state, patience = -1, None, 0
    t0 = time.time(); pre_rng = np.random.default_rng(SEED)
    for ep in range(P_EPOCHS):
        pre_rng.shuffle(ptr)
        for i in range(0, len(ptr), BATCH):
            bi = ptr[i:i + BATCH]
            xb_ids = POOL_I[bi]
            m = np.random.rand(*xb_ids.shape) < MASK_RATE
            xb = onehot5(xb_ids, m).cuda()
            tgt = torch.from_numpy(xb_ids).long().cuda()
            logits = model(xb)  # (B, 4, L)
            ce = F.cross_entropy(logits, tgt, reduction="none")  # (B, L); classes on dim 1
            sel = torch.from_numpy(m).cuda() & (tgt < 4)
            loss = ce[sel].mean() if sel.any() else ce.sum() * 0.0
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():  # held-out masked-position accuracy
            model.eval(); correct = ntot = 0
            for i in range(0, len(ho), 2048):
                xb_ids = POOL_I[ho[i:i + 2048]]
                m = np.random.default_rng(1).random(xb_ids.shape) < MASK_RATE
                pred = model(onehot5(xb_ids, m).cuda()).argmax(dim=1).cpu().numpy()
                valid = m & (xb_ids < 4)
                correct += int((pred[valid] == xb_ids[valid]).sum()); ntot += int(valid.sum())
            model.train()
            acc = correct / max(ntot, 1)
        print(f"pretrain epoch {ep}: held-out masked acc {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc > best_acc:
            best_acc, patience = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= P_PAT: break
    convw = best_state["conv.weight"][:, :4, :].clone()  # drop the MASK input channel
    convb = best_state["conv.bias"].clone()
    pre_res = {"variant": variant, "pool": pool_info, "pretrain": {
        "mask_rate": MASK_RATE, "epochs_cap": P_EPOCHS, "heldout_masked_acc": float(best_acc),
        "n_pretrain": int(len(ptr)), "n_holdout": int(len(ho)), "seconds": round(time.time() - t0, 1)}}
    if SEED == 0:  # trunk to the model repo (all arms for the record; tiny files)
        save_file({"conv.weight": convw.contiguous(), "conv.bias": convb.contiguous()}, "trunk.safetensors")
        api.upload_file(path_or_fileobj="trunk.safetensors", path_in_repo=f"{PFX}exp60_{bio}_{variant}_trunk_seed{SEED}.safetensors",
                        repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp60 {bio} {variant} trunk seed{SEED}")


# ---------- classification (standard ShallowCNN protocol; 4-channel conv) ----------
class ClsCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, NF, KW, padding=KW // 2)
        if convw is not None:
            with torch.no_grad():
                self.conv.weight.copy_(convw); self.conv.bias.copy_(convb)
        self.fc = nn.Linear(NF, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return self.fc(h).squeeze(-1)


OH4 = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH4[t][:, :, :4].permute(0, 2, 1).float()


@torch.no_grad()
def predict(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


torch.manual_seed(SEED)
model = ClsCNN().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
tr_idx = np.where(tr)[0]; va_idx = np.where(va)[0]
best_val, best_state, patience = -1, None, 0
rng = np.random.default_rng(SEED)
t0 = time.time()
for ep in range(C_EPOCHS):
    rng.shuffle(tr_idx)
    for i in range(0, len(tr_idx), BATCH):
        bi = tr_idx[i:i + BATCH]
        xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
        flip = torch.rand(len(bi), device="cuda") < 0.5
        xb[flip] = rc(xb[flip])
        loss = F.binary_cross_entropy_with_logits(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    pv = predict(model, va_idx)
    vauc = fast_auc(Y[va_idx], pv)
    if vauc > best_val:
        best_val, patience = vauc, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience += 1
        if patience >= C_PAT: break
model.load_state_dict(best_state)
print(f"classification: val AUC {best_val:.4f} ({time.time()-t0:.0f}s)", flush=True)

mte = np.where(te)[0]
pte = predict(model, mte)
res = {"biosample": bio, "variant": variant, "seed": SEED, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "val_auc": best_val, "full_auc": fast_auc(yte, pte), "matched_auc": fast_auc(yte[MK], pte[MK])}
res["full_minus_matched_gap"] = res["full_auc"] - res["matched_auc"]
res["pretraining"] = pre_res
res["classify_seconds"] = round(time.time() - t0, 1)
# matched-set predictions + coordinates for offline R1/R2 pairing in aggregate.py
res["pred"] = {"start": d.start.values[te][MK].astype(int).tolist(),
               "y": yte[MK].astype(int).tolist(),
               "p": [round(float(x), 6) for x in pte[MK]]}

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp60_{bio}_{variant}_seed{SEED}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp60 {bio} {variant} seed{SEED}")
print(json.dumps({k: v for k, v in res.items() if k != "pred"}, indent=1), flush=True)
print("DONE", flush=True)
