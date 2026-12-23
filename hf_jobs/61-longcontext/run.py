"""Experiment 61 (long context): 2 kb / 4 kb windows around the same centres.

Precommitted design and rules: docs/research/exp54_63_plans.md section 61. This script trains and
reports per biosample; the aggregate R1 verdict (>= 2 of 3 biosamples bootstrap-positive) is read
from the three result JSONs offline.

Usage: python run.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional per-split row cap (smoke only)

Genome source (pinned, per the plan's "pin a UCSC download in the job"): UCSC hg38 chromFa
tarball https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chromFa.tar.gz (983,726,049
bytes at plan time). DEVIATION from the plan's wording: UCSC does not publish per-chromosome
chromFa files for hg38 (https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromFa/chrN.fa.gz -> 404
for all N), so the pinned chromFa tarball is downloaded once per job and ONLY the needed
chromosome members (the parquet's chromosomes, chr1-22,X,Y) are extracted. The download is
recorded in the run record (url, bytes, sha256, seconds). Sanity check (stronger than the plan's
"verify a few windows"): EVERY extracted window's 1 kb core is compared to the parquet sequence;
the match rate is reported and asserted >= 0.90.

Windows: same centres c0 = (start+end)//2; 2 kb = [c0-1000, c0+1000), 4 kb = [c0-2000, c0+2000).
Rows are dropped per length if the interval leaves the chromosome or > 5% of its bases are N
(counts reported). Models trained at BOTH lengths on the same surviving train rows (so the R1
paired comparison isolates window length, not data amount): ShallowCNN (128 filters, width 15,
the exp 41/42 trunk), tuned 6-mer XGBoost (24-trial validation search, exp 39/42 protocol), CIM
(exp 39 variant=full: 128 motifs, 64 JASPAR-seeded, rank 8, composition standardisation), all
seed 0 (the plan's R1 is a paired comparison; exp 39 precedent: paired bootstrap on seed-0
predictions; the single seed is a documented deviation from the 3-seed benchmark convention).
R1: paired window bootstrap (B=2000, rng 0) of AUROC(2 kb) - AUROC(1 kb) on the COMMON matched
test windows (in the 1 kb matched set AND the 2 kb matched set; the matched protocol itself is
unchanged: GC x CpG o/e 8x8, matched on the length's own gc/cpG values). 4 kb is eval-only (the
plan's "if cheap"): the 2 kb-trained models scored on 4 kb windows (all three architectures are
length-agnostic), giving R2's full-minus-matched gap at 1/2/4 kb.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar (PxALabs/irg-jaspar2024).
Outputs: exp61_{bio}.json -> PxALabs/irg-cim-runs; seed-0 models (cnn/cim at 1 kb and 2 kb) ->
PxALabs/irg-cim-models as exp61_{bio}_{model}_len{1000|2000}_seed0.safetensors.
"""
import hashlib, json, os, subprocess, sys, tarfile, time, urllib.request

for _att in range(3):  # transient PyPI read timeouts happen on the cluster
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0: break
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import save_file
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chromFa.tar.gz"
NT, XCAP, XES, BOOT = (2, 1500, 40, 100) if SMOKE else (24, 1500, 40, 2000)
C_EPOCHS, C_PAT = (3, 2) if SMOKE else (60, 8)
M_EPOCHS, M_PAT = (3, 2) if SMOKE else (30, 5)
N_MOTIFS, WIDTH, N_SEEDED, RANK, MBATCH = 128, 19, 64, 8, 256
NF, KW, BATCH, LR, WD = 128, 15, 256, 1e-3, 0.01
api = HfApi(token=tokn)
torch.manual_seed(0); np.random.seed(0)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- benchmark data (helpers verbatim from the templates) ----------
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
CHROMS = d.chrom.values; START = d.start.values.astype(np.int64)
C0 = ((d.start.values.astype(np.int64)) + (d.end.values.astype(np.int64))) // 2
N = len(d)
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])  # 1 kb, from the parquet


def cpg_oe(seqs_):
    out = np.zeros(len(seqs_), dtype=np.float32)
    for i, s in enumerate(seqs_):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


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


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


print(bio, "rows", N, "train", tr.sum(), "val", va.sum(), "test", te.sum(), flush=True)


def stats_from_codes(codes):  # codes (M, L) uint8, ACGT=0..3, N=4 -> gc and cpg_oe (cpg_oe formula verbatim)
    gc = np.zeros(len(codes), dtype=np.float32); oe = np.zeros(len(codes), dtype=np.float32)
    for i in range(0, len(codes), 20000):
        blk = codes[i:i + 20000]
        L = blk.shape[1]
        nC = (blk == 1).sum(1); nG = (blk == 2).sum(1)
        cg = ((blk[:, :-1] == 1) & (blk[:, 1:] == 2)).sum(1)
        gc[i:i + 20000] = ((nC + nG) / L).astype(np.float32)
        oe[i:i + 20000] = ((cg / L) / (np.maximum(nC, 1) / L * np.maximum(nG, 1) / L)).astype(np.float32)
    return gc, oe


# ---------- genome download (pinned URL; recorded in the run record) ----------
dl = {"url": URL}
t0 = time.time()
path = "/tmp/hg38.chromFa.tar.gz"
for att in range(3):
    try:
        urllib.request.urlretrieve(URL, path)
        break
    except Exception as e:
        print("download attempt", att, "failed:", e, flush=True)
        if att == 2: raise
        time.sleep(10)
dl["seconds"] = round(time.time() - t0, 1)
h = hashlib.sha256()
with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 22), b""): h.update(chunk)
dl["bytes"] = int(os.path.getsize(path)); dl["sha256"] = h.hexdigest()
print("downloaded", dl["bytes"], "bytes in", dl["seconds"], "s", flush=True)

# ---------- extract 2 kb / 4 kb windows chromosome by chromosome ----------
need = set(CHROMS.tolist())
X2 = np.full((N, 2000), 4, dtype=np.uint8); ok2 = np.zeros(N, dtype=bool)
X4 = np.full((N, 4000), 4, dtype=np.uint8); ok4 = np.zeros(N, dtype=bool)
t0 = time.time(); found = {}
with tarfile.open(path, "r:gz") as tf:
    for member in tf:
        base = os.path.basename(member.name)
        chrom = base[:-3] if base.endswith(".fa") else base
        if not member.isfile() or chrom not in need or chrom in found: continue
        fh = tf.extractfile(member)
        seq = "".join(fh.read().decode("ascii", "ignore").split("\n")[1:]).upper()  # drops the >chrN header line
        found[chrom] = len(seq)
        for i in np.where(CHROMS == chrom)[0]:
            c0 = C0[i]
            a, b = c0 - 1000, c0 + 1000
            if 0 <= a and b <= len(seq):
                s2 = seq[a:b]
                if s2.count("N") <= 100:  # <= 5% of 2000
                    X2[i] = LUT[np.frombuffer(s2.encode(), dtype=np.uint8)]; ok2[i] = True
            a, b = c0 - 2000, c0 + 2000
            if 0 <= a and b <= len(seq):
                s4 = seq[a:b]
                if s4.count("N") <= 200:  # <= 5% of 4000
                    X4[i] = LUT[np.frombuffer(s4.encode(), dtype=np.uint8)]; ok4[i] = True
        del seq
        print(f"extracted {chrom} ({found[chrom]} bp, {time.time()-t0:.0f}s)", flush=True)
assert need <= set(found), f"missing chromosomes in tarball: {need - set(found)}"
dl["chroms"] = sorted(found)
os.remove(path)

# sanity check: the 1 kb core of every extracted window equals the parquet sequence
mr2 = float((((X2[:, 500:1500] == XI).all(axis=1)) & ok2).sum() / max(ok2.sum(), 1))
mr4 = float((((X4[:, 1500:2500] == XI).all(axis=1)) & ok4).sum() / max(ok4.sum(), 1))
print(f"midsection match rate: 2kb {mr2:.4f} ({ok2.sum()} ok), 4kb {mr4:.4f} ({ok4.sum()} ok)", flush=True)
assert mr2 >= 0.90 and mr4 >= 0.90, "genome/parquet mismatch - wrong build?"

# gc / CpG o/e per length (cpg_oe formula verbatim; computed from the extracted sequences)
gc1 = d.gc.values.astype(np.float32); oe1 = cpg_oe(seqs)
gc2, oe2 = stats_from_codes(X2)
gc4, oe4 = stats_from_codes(X4)

# matched masks per length (the protocol's own gc/cpG values at that length), on test rows only
te_idx = np.where(te)[0]
te_ok_idx = np.where(te & ok2)[0]
t4 = np.where(te & ok4)[0]
mk1 = np.zeros(N, dtype=bool); mk1[te_idx[matched_mask(gc1[te], oe1[te], Y[te])]] = True
mk2 = np.zeros(N, dtype=bool); mk2[te_ok_idx[matched_mask(gc2[te_ok_idx], oe2[te_ok_idx], Y[te_ok_idx])]] = True
mk4 = np.zeros(N, dtype=bool); mk4[t4[matched_mask(gc4[t4], oe4[t4], Y[t4])]] = True
common = mk1 & mk2  # R1 paired basis
print(f"matched: 1kb {mk1.sum()}, 2kb {mk2.sum()}, common {common.sum()}, 4kb {mk4.sum()}", flush=True)

tr_ok = tr & ok2; va_ok = va & ok2  # same training rows at both lengths

OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(a.astype(np.int64)).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


pos_in_te = np.full(N, -1); pos_in_te[te_idx] = np.arange(len(te_idx))


def to_te_order(preds, row_idx):
    out = np.full(len(te_idx), np.nan, dtype=np.float32)
    out[pos_in_te[row_idx]] = preds
    return out


# ---------- ShallowCNN ----------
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
def cnn_predict(state, X, idx_np, bs=512):
    model = ShallowCNN().cuda(); model.load_state_dict(state); model.eval()
    out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(X[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    return torch.cat(out).numpy()


def train_cnn(X, tag):
    torch.manual_seed(0)
    model = ShallowCNN().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    tri = np.where(tr_ok)[0]; vai = np.where(va_ok)[0]
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ep in range(C_EPOCHS):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(X[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        auc = fast_auc(Y[vai], cnn_predict({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, X, vai))
        if auc > best: best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= C_PAT: break
    print(f"cnn {tag}: val {best:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return best, best_state


cnn1_val, cnn1_state = train_cnn(XI, "1kb")
cnn2_val, cnn2_state = train_cnn(X2, "2kb")
te_ok_idx = np.where(te & ok2)[0]
p_cnn1 = cnn_predict(cnn1_state, XI, te_ok_idx)
p_cnn2 = cnn_predict(cnn2_state, X2, te_ok_idx)
p_cnn4 = cnn_predict(cnn2_state, X4, t4, bs=256)


# ---------- 6-mer XGBoost (24-trial validation search; the booster is kept for the 4 kb eval) ----------
def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, okk = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; okk &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[okk], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


def xgb_search(KM, tag):
    tri = np.where(tr_ok)[0]; vai = np.where(va_ok)[0]
    dtr = xgb.QuantileDMatrix(KM[tri], Y[tri], max_bin=128)
    dva = xgb.QuantileDMatrix(KM[vai], Y[vai], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(KM[te_ok_idx], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best = (-1, None, None, None); t0 = time.time()

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
    for i in range(NT):
        c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
             "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
             "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
             "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=XCAP, evals=[(dva, "val")], early_stopping_rounds=XES, verbose_eval=False)
        if bst.best_score > best[0]:
            best = (float(bst.best_score), {"trial": i, **c, "best_iteration": int(bst.best_iteration)},
                    bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)), bst)
    print(f"xgb {tag}: best val {best[0]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return best


KM1 = kmer_features(XI)
v1, cfg1, p_xgb1, _ = xgb_search(KM1, "1kb")
del KM1
KM2 = kmer_features(X2)
v2, cfg2, p_xgb2, bst2 = xgb_search(KM2, "2kb")
del KM2
KM4 = kmer_features(X4[t4])
dte4 = xgb.QuantileDMatrix(KM4, max_bin=128)
p_xgb4 = bst2.predict(dte4)
del KM4, dte4


# ---------- CIM (exp 39 protocol; variant=full) ----------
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


def pad_to_width(pwm):
    w = pwm.shape[0]
    if w == WIDTH: return pwm
    out = np.full((WIDTH, 4), 0.25, dtype=np.float32)
    off = (WIDTH - w) // 2
    out[off:off + w] = pwm
    return out


cand = {k: pad_to_width(v) for k, v in fits.items()}


def select_seeds(X):
    sub = np.random.default_rng(0).choice(np.where(tr_ok)[0], size=min(1000, int(tr_ok.sum())), replace=False)
    xs = onehot(X[sub]).cuda()
    scoring = {}
    with torch.no_grad():
        for k, pwm in cand.items():
            w = torch.from_numpy(np.log(np.clip(pwm, 1e-4, None) / 0.25).T).float().cuda()
            s = F.conv1d(xs, w.unsqueeze(0).flip(dims=[2]), padding=WIDTH // 2)
            scoring[k] = float(s.max(dim=2).values.mean())
    top = sorted(scoring, key=scoring.get, reverse=True)[:N_SEEDED]
    seed_logodds = torch.from_numpy(np.stack([np.log(np.clip(cand[k], 1e-4, None) / 0.25).T for k in top])).float()
    return top, seed_logodds


class CIM(nn.Module):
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
        lin = z @ self.w
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)
        return self.bias + lin + pair


def train_cim(X, tag):
    top, seed_logodds = select_seeds(X)
    torch.manual_seed(0)
    model = CIM(seed_logodds).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    tri = np.where(tr_ok)[0]; vai = np.where(va_ok)[0]
    best, best_state, patience = -1, None, 0
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ep in range(M_EPOCHS):
        rng.shuffle(tri)
        for i in range(0, len(tri), MBATCH):
            bi = tri[i:i + MBATCH]
            xb = onehot(X[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb) + 1.0 * ((model.motif.weight[:N_SEEDED] - model.seed_anchor) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pv = []
            for k in range(0, len(vai), 1024):
                xb = onehot(X[vai[k:k + 1024]]).cuda()
                pv.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
            auc = fast_auc(Y[vai], torch.cat(pv).numpy())
        print(f"cim {tag} epoch {ep}: val AUC {auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if auc > best: best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= M_PAT: break
    return best, best_state, top


def cim_predict(state, X, idx_np, bs=1024):
    model = CIM(torch.zeros(N_SEEDED, 4, WIDTH)).cuda(); model.load_state_dict(state); model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx_np), bs):
            xb = onehot(X[idx_np[i:i + bs]]).cuda()
            out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    return torch.cat(out).numpy()


cim1_val, cim1_state, seeds1 = train_cim(XI, "1kb")
cim2_val, cim2_state, seeds2 = train_cim(X2, "2kb")
p_cim1 = cim_predict(cim1_state, XI, te_ok_idx)
p_cim2 = cim_predict(cim2_state, X2, te_ok_idx)
p_cim4 = cim_predict(cim2_state, X4, t4, bs=256)

# ---------- assemble predictions in test order; AUROCs; R1 paired bootstrap ----------
P1 = {"cnn": to_te_order(p_cnn1, te_ok_idx), "xgb": to_te_order(p_xgb1, te_ok_idx), "cim": to_te_order(p_cim1, te_ok_idx)}
P2 = {"cnn": to_te_order(p_cnn2, te_ok_idx), "xgb": to_te_order(p_xgb2, te_ok_idx), "cim": to_te_order(p_cim2, te_ok_idx)}
P4 = {"cnn": to_te_order(p_cnn4, t4), "cim": to_te_order(p_cim4, t4), "xgb": to_te_order(p_xgb4, t4)}
y_te = Y[te_idx]; m1f = mk1[te_idx]; m2f = mk2[te_idx]; m4f = mk4[te_idx]; comf = common[te_idx]


def safe_auc(mask):
    def f(p):
        sel = mask & np.isfinite(p)
        return fast_auc(y_te[sel], p[sel])
    return f


r1 = {}
for fam in ("cnn", "xgb", "cim"):
    a, b = P1[fam][comf], P2[fam][comf]  # 1 kb vs 2 kb on the common matched windows
    y = y_te[comf]
    brng = np.random.default_rng(0); n = len(y); gaps = []
    for _ in range(BOOT):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        gaps.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    gaps = np.array(gaps)
    r1[fam] = {"point": fast_auc(y, b) - fast_auc(y, a),
               "lo": float(np.percentile(gaps, 2.5)), "hi": float(np.percentile(gaps, 97.5))}

res = {
    "biosample": bio, "smoke": SMOKE, "genome_download": dl,
    "extraction": {"n_rows": int(N), "ok2": int(ok2.sum()), "ok4": int(ok4.sum()),
                   "dropped_edge_or_n_2kb": int(N - ok2.sum()), "dropped_edge_or_n_4kb": int(N - ok4.sum()),
                   "mid_match_rate_2kb": mr2, "mid_match_rate_4kb": mr4},
    "n": {"train_ok2": int(tr_ok.sum()), "val_ok2": int(va_ok.sum()), "test_ok2": int(len(te_ok_idx)),
          "matched_1kb": int(mk1.sum()), "matched_2kb": int(mk2.sum()), "common": int(common.sum()), "matched_4kb": int(mk4.sum())},
    "1kb": {}, "2kb": {}, "4kb_eval_only_2kb_models": {},
    "r1_bootstrap_2kb_minus_1kb_common_matched": r1,
}
for fam in ("cnn", "xgb", "cim"):
    res["1kb"][fam] = {"val_auc": {"cnn": cnn1_val, "xgb": v1, "cim": cim1_val}[fam],
                       "full_auc": safe_auc(np.ones_like(y_te, dtype=bool))(P1[fam]),
                       "matched_auc": safe_auc(m1f)(P1[fam])}
    res["1kb"][fam]["full_minus_matched_gap"] = res["1kb"][fam]["full_auc"] - res["1kb"][fam]["matched_auc"]
    res["2kb"][fam] = {"val_auc": {"cnn": cnn2_val, "xgb": v2, "cim": cim2_val}[fam],
                       "full_auc": safe_auc(np.isfinite(P2[fam]))(P2[fam]),
                       "matched_auc": safe_auc(m2f)(P2[fam])}
    res["2kb"][fam]["full_minus_matched_gap"] = res["2kb"][fam]["full_auc"] - res["2kb"][fam]["matched_auc"]
    res["4kb_eval_only_2kb_models"][fam] = {"full_auc": safe_auc(np.isfinite(P4[fam]))(P4[fam]),
                                            "matched_auc": safe_auc(m4f)(P4[fam])}
    res["4kb_eval_only_2kb_models"][fam]["full_minus_matched_gap"] = res["4kb_eval_only_2kb_models"][fam]["full_auc"] - res["4kb_eval_only_2kb_models"][fam]["matched_auc"]
res["1kb"]["xgb"]["config"] = cfg1; res["2kb"]["xgb"]["config"] = cfg2
res["1kb"]["cim"]["seed_jaspar_ids"] = seeds1; res["2kb"]["cim"]["seed_jaspar_ids"] = seeds2
res["pred_common"] = {"y": y_te[comf].astype(int).tolist(), "start": START[te_idx][comf].astype(int).tolist(),
                      **{f"{fam}_1kb": [round(float(x), 6) for x in P1[fam][comf]] for fam in P1},
                      **{f"{fam}_2kb": [round(float(x), 6) for x in P2[fam][comf]] for fam in P2}}

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp61_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp61 {bio} long-context results")
for name, state in [("cnn_len1000", cnn1_state), ("cnn_len2000", cnn2_state), ("cim_len1000", cim1_state), ("cim_len2000", cim2_state)]:
    save_file({k: v.contiguous() for k, v in state.items()}, "m.safetensors")
    api.upload_file(path_or_fileobj="m.safetensors", path_in_repo=f"{PFX}exp61_{bio}_{name}_seed0.safetensors",
                    repo_id=MODELS_REPO, repo_type="model", commit_message=f"exp61 {bio} {name} seed0")
print(json.dumps({k: v for k, v in res.items() if k != "pred_common"}, indent=1), flush=True)
print("DONE", flush=True)
