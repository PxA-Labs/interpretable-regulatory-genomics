"""Experiment 51 (weak-label scaling): does 10x more, weaker-labeled genome-wide DNase-peak data
fix or amplify composition reliance?

Precommitted design and rules: docs/research/exp49_53_plans.md section 51.

Usage: python build_and_train.py BIOSAMPLE VOLUME [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878
  VOLUME:    1x | 3x | 10x     LIMIT: optional row cap (smoke only; never for the full run)

Volume cells (volume unit = the benchmark cCRE training positives, P1):
  1x  = the cCRE benchmark training split as-is (the reference point, "1x (cCRE benchmark)");
  3x, 10x = the benchmark training split PLUS weak positives = the biosample's DNase peak
        regions (ENCODE, released, GRCh38, from the exp-41-pinned DNase experiments), built as
        peak-summit-centred 1 kb windows (deduplicated: greedy non-overlapping by summit;
        windows overlapping any benchmark window of the biosample are dropped so the weak data
        is disjoint new signal), capped at (V-1) x P1 weak positives (and by availability);
        negatives = genome windows GC+CpG 8x8-matched to the added weak positives (drawn from
        the train chromosomes, not overlapping any DNase peak or benchmark window), one per
        weak positive. Weak positives come from the TRAIN chromosomes only (chr1-14, X, Y), so
        the evaluation on the benchmark's test chromosomes is leak-free. The weak pool order is
        rng(0)-shuffled and the 3x set is a prefix of the 10x set (nested volumes).
  Deviation from the plan (reported, not silent): the pinned DNase experiments hold far fewer
  peaks than 10x cCRE volume for k562/gm12878, so those cells cap at availability; when the
  capped 10x set is IDENTICAL to the capped 3x set the job records identity and exits without
  retraining (a duplicate would be deterministic noise).
Peak files (all released GRCh38 "peaks" output-type bed.gz of the pinned experiment, md5-checked,
union over files, dedup by summit window): accessions embedded below. Reference genome:
UCSC hg38.fa.gz (size-pinned). Models: ShallowCNN (exp-42 recipe) and tuned 6-mer XGBoost
(grid-42 protocol, 24-trial validation search), both with model selection on the benchmark
validation (cCRE) AUROC only. Evaluation: the SAME cCRE test sets as the benchmark (full and
GC+CpG 8x8 matched AUROC, matched_mask verbatim). R1 (aggregate, later): matched AUROC rises
with volume (positive slope, bootstrap interval excluding 0); R2: full-minus-matched gap
trajectory. Per-cell window bootstrap (B=2000) of the matched AUROC is included for the
aggregate step. XGB rows are capped at 200k (rng-0 subsample, recorded) for memory.
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
Outputs: result JSON -> PxALabs/irg-cim-runs as {pfx}exp51_{bio}_{vol}.json.
"""
import gzip, hashlib, json, os, subprocess, sys, time, urllib.request

tokn = os.environ["HF_TOKEN"]
RUNS_REPO = "PxALabs/irg-cim-runs"
bio, vol = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
assert bio in ("tcell", "k562", "gm12878") and vol in ("1x", "3x", "10x") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
VMULT = int(vol[:-1])
GENOME_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
GENOME_BYTES = 983659424
PEAKS = {  # exp-41-pinned DNase experiments; all released GRCh38 "peaks" bed.gz files, md5-pinned
    "tcell": ("ENCSR400YJR", [("ENCFF524ZRE", "b408c68b399bd53caaed3cff6a09694c", "narrowPeak"),
                              ("ENCFF550EQD", "2adee65449f8ee0b8dcc09049bb9a799", "narrowPeak"),
                              ("ENCFF007AMT", "a8996aa6ae9453503ee15537cd6a361b", "bed8"),
                              ("ENCFF666EWA", "d6b6bc526d1adcc09dbe22e70edfbc09", "bed8")]),
    "k562": ("ENCSR500NAJ", [("ENCFF795OZT", "dd46a065cfacc2361df25d040bcb8d72", "bed8"),
                             ("ENCFF703TEZ", "73890592cce90e786eb64ca9c7023419", "bed8")]),
    "gm12878": ("ENCSR581CCT", [("ENCFF384OTX", "cfa5c7cee0bc97e994bd9f26ae4bfb63", "bed8"),
                                ("ENCFF647XPG", "ddd967016bc070826423794187c15786", "bed8"),
                                ("ENCFF486VDW", "80701707d9ec0ef0a478a6fd8d030347", "bed8"),
                                ("ENCFF712BGL", "aab35dc9f65b318b6fa1ed74d56d77c5", "bed8"),
                                ("ENCFF129HFG", "148bb905bdd66c1216dc462dcc44ad61", "bed8"),
                                ("ENCFF849NFR", "386040ca786e3b04e9dc5be7f7986d82", "bed8")]),
}
TRAIN_CHROMS = [f"chr{i}" for i in range(1, 15)] + ["chrX", "chrY"]
NF, KW, EPOCHS, PATIENCE, LR, WD, BATCH = 128, 15, (3 if SMOKE else 60), (2 if SMOKE else 8), 1e-3, 0.01, 256
XTRIALS = 2 if SMOKE else 24
XGB_ROW_CAP = 200_000
B_BOOT = 2000
WLEN = 1000

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy",
                    "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "pyfaidx", "safetensors"],
                   capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
from scipy.stats import rankdata
import xgboost as xgb
import pyfaidx

api = HfApi(token=tokn)
T0 = time.time()
torch.manual_seed(0); np.random.seed(0)


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i


def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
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


# ---------- benchmark data ----------
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]
seqs = d.sequence.tolist()
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
P1 = int(Y[tr].sum())  # volume unit: benchmark cCRE train positives
gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)
MK = matched_mask(gc[te], oe[te], Y[te]); yte = Y[te]
print(bio, vol, "benchmark train", tr.sum(), "P1", P1, "test", te.sum(), "matched", MK.sum(), flush=True)


# ---------- weak-label build (3x / 10x only) ----------
def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def download(url, path, size=None):
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, path)
    if size is not None:
        assert os.path.getsize(path) == size, f"size mismatch for {path}: {os.path.getsize(path)} != {size}"
    return path


def parse_peak_file(path, ftype, chromset):
    """-> list of (chrom, summit, start, end)"""
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            c = line.split("\t")
            chrom = c[0]
            if chrom not in chromset:
                continue
            start, end = int(c[1]), int(c[2])
            if ftype == "narrowPeak":
                so = int(c[9]) if len(c) > 9 and c[9] not in ("-1", ".") else (end - start) // 2
                summit = start + so
            else:  # bed8: chrom start end id max_density summit_density summit smoothed_peak_height
                summit = int(c[6]) if len(c) > 6 else (start + end) // 2
            out.append((chrom, summit, start, end))
    return out


def overlaps_any(starts, prefmax_end, ws, we):
    """starts sorted; prefmax_end = prefix max of interval ends in start order. Vectorised."""
    j = np.searchsorted(starts, we, side="left")
    ok = j > 0
    ok[ok] = prefmax_end[j[ok] - 1] > ws[ok]
    return ok


def build_weak(n_weak_target):
    """-> (pos_rows, seqs_p, neg_rows, seqs_n, n_raw_summits); capped at n_weak_target."""
    exp_acc, files = PEAKS[bio]
    gpath = download(GENOME_URL, "/tmp/hg38.fa.gz", GENOME_BYTES)
    if not os.path.exists("/tmp/hg38.fa"):
        with gzip.open(gpath, "rb") as fin, open("/tmp/hg38.fa", "wb") as fout:
            while True:  # stream the gunzip (3.1 GB) in chunks
                blk = fin.read(1 << 24)
                if not blk:
                    break
                fout.write(blk)
    fa = pyfaidx.Fasta("/tmp/hg38.fa")  # builds the index on first open
    chromset = set(fa.keys())
    chromlen = {c: len(fa[c]) for c in chromset}
    print(f"genome ready ({time.time()-T0:.0f}s)", flush=True)
    # peaks: union over pinned files, md5-checked
    summ, peak_iv = {}, {}
    for acc, md5, ftype in files:
        p = download(f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz",
                     f"/tmp/{acc}.bed.gz")
        got = md5sum(p)
        assert got == md5, f"MD5 MISMATCH {acc}: {got} != {md5} - aborting"
        for chrom, s, st, en in parse_peak_file(p, ftype, chromset):
            summ.setdefault(chrom, []).append(s)
            peak_iv.setdefault(chrom, []).append((st, en))
        print(f"{acc}: md5 ok", flush=True)
    # benchmark windows per chrom (sorted starts + prefix-max ends) for disjointness
    bwin = {}
    for chrom, w in d.groupby("chrom"):
        bs = np.sort(w.start.values.astype(np.int64))
        be = w.end.values.astype(np.int64)[np.argsort(w.start.values.astype(np.int64))]
        bwin[chrom] = (bs, np.maximum.accumulate(be))
    # peak intervals per chrom (sorted starts + prefix-max ends) for negative exclusion
    pk = {}
    for chrom, ivs in peak_iv.items():
        if chrom in chromset:
            arr = np.array(ivs, dtype=np.int64)
            o = np.argsort(arr[:, 0])
            pk[chrom] = (arr[o, 0], np.maximum.accumulate(arr[o, 1]))
    # weak positive candidates: summit-centred 1kb windows on train chroms, greedy non-overlap
    pos_rows = []
    for chrom in TRAIN_CHROMS:
        if chrom not in summ or chrom not in chromset:
            continue
        ss = np.sort(np.array(summ[chrom], dtype=np.int64))
        L = chromlen[chrom]
        ss = np.unique(ss[(ss >= WLEN // 2) & (ss + WLEN // 2 <= L)])
        bs, pm = bwin.get(chrom, (np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
        last = -10 ** 9
        for s in ss:
            if s - last < WLEN:  # non-overlapping 1kb windows (greedy by summit order)
                continue
            ws, we = s - WLEN // 2, s + WLEN // 2
            if len(bs) and overlaps_any(bs, pm, np.array([ws]), np.array([we]))[0]:
                continue  # overlaps a benchmark window -> not disjoint new data
            last = s
            pos_rows.append((chrom, ws, we))
    print(f"weak pool after dedup+benchmark-exclusion: {len(pos_rows)}", flush=True)
    rng = np.random.default_rng(0)  # pool order fixed; the 3x set is a prefix of the 10x set
    pos_rows = [pos_rows[i] for i in rng.permutation(len(pos_rows))]
    pos_rows = pos_rows[:min(n_weak_target, len(pos_rows))]
    seqs_p = [str(fa[c][ws:we]).upper() for c, ws, we in pos_rows]
    keep = [i for i, s in enumerate(seqs_p) if len(s) == WLEN and set(s) <= set("ACGT")]
    pos_rows = [pos_rows[i] for i in keep]; seqs_p = [seqs_p[i] for i in keep]
    gc_p = np.array([s.count("G") + s.count("C") for s in seqs_p], dtype=np.float32) / WLEN
    oe_p = cpg_oe(seqs_p)
    n_raw = int(sum(len(v) for v in summ.values()))
    print(f"weak positives kept: {len(seqs_p)} (target {n_weak_target})", flush=True)
    # negatives GC+CpG 8x8 matched to the weak positives, from train chroms
    nb = 8
    gedges = np.quantile(gc_p, np.linspace(0, 1, nb + 1)[1:-1])
    oedges = np.quantile(oe_p, np.linspace(0, 1, nb + 1)[1:-1])
    gb = np.digitize(gc_p, gedges); ob = np.digitize(oe_p, oedges)
    quota = np.zeros((nb, nb), dtype=np.int64)
    for g, o in zip(gb, ob):
        quota[g, o] += 1
    filled = np.zeros_like(quota)
    tcl = [c for c in TRAIN_CHROMS if c in chromset]
    clw = np.array([max(chromlen[c] - WLEN, 1) for c in tcl], dtype=np.float64)
    clw /= clw.sum()
    neg_rows, seqs_n = [], []
    nrng = np.random.default_rng(1)
    need = int(quota.sum())
    npass = 0
    while filled.sum() < need and npass < 400:
        npass += 1
        B = 4096
        cand = {}
        for c in nrng.choice(len(tcl), size=B, p=clw):
            chrom = tcl[int(c)]
            ws = int(nrng.integers(0, max(chromlen[chrom] - WLEN, 1)))
            cand.setdefault(chrom, []).append(ws)
        for chrom, ws_list in cand.items():
            ws_a = np.array(ws_list, dtype=np.int64); we_a = ws_a + WLEN
            bad = np.zeros(len(ws_a), dtype=bool)
            if chrom in pk:
                bad |= overlaps_any(pk[chrom][0], pk[chrom][1], ws_a, we_a)
            if chrom in bwin and len(bwin[chrom][0]):
                bad |= overlaps_any(bwin[chrom][0], bwin[chrom][1], ws_a, we_a)
            for k in np.where(~bad)[0]:
                if filled.sum() >= need:
                    break
                s = str(fa[chrom][ws_a[k]:we_a[k]]).upper()
                if len(s) != WLEN or not set(s) <= set("ACGT"):
                    continue
                g = (s.count("G") + s.count("C")) / WLEN
                oe_v = (s.count("CG") / WLEN) / (max(s.count("C"), 1) / WLEN * max(s.count("G"), 1) / WLEN)
                gg = int(np.digitize(np.float32(g), gedges)); oo = int(np.digitize(np.float32(oe_v), oedges))
                if filled[gg, oo] < quota[gg, oo]:
                    filled[gg, oo] += 1
                    neg_rows.append((chrom, int(ws_a[k]), int(we_a[k])))
                    seqs_n.append(s)
        print(f"  neg fill {filled.sum()}/{need} (pass {npass}, {time.time()-T0:.0f}s)", flush=True)
    return pos_rows, seqs_p, neg_rows, seqs_n, n_raw


if VMULT > 1:
    n_weak_target = (VMULT - 1) * P1
    if SMOKE:
        n_weak_target = min(n_weak_target, LIMIT * 2)
    pos_rows, seqs_p, neg_rows, seqs_n, n_raw_peaks = build_weak(n_weak_target)
    # identity check: pool below the 3x target => capped 10x set == capped 3x set (skip retraining)
    if VMULT == 10 and len(pos_rows) < 2 * P1 and not SMOKE:
        res = {"exp": 51, "biosample": bio, "volume": vol, "smoke": SMOKE,
               "identical_set_to": "3x",
               "reason": (f"weak pool ({len(pos_rows)}) below both the 3x ({2*P1}) and 10x ({9*P1}) "
                          "targets; the capped 10x set is identical to the capped 3x set"),
               "n_weak_pos": len(pos_rows), "weak_target": n_weak_target}
        jdump(res, "res.json")
        api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp51_{bio}_{vol}.json",
                        repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp51 {bio} {vol} (identical to 3x)")
        print(json.dumps(res, indent=1), flush=True)
        print("DONE", flush=True)
        sys.exit(0)
    # augmented training set: benchmark train rows + weak positives + matched negatives
    tr_idx = np.where(tr)[0]
    Xa = [XI[tr_idx]]
    ya = [Y[tr_idx]]
    Xa.append(np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs_p]))
    ya.append(np.ones(len(seqs_p), dtype=np.int64))
    Xa.append(np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs_n]))
    ya.append(np.zeros(len(seqs_n), dtype=np.int64))
    XI_tr = np.concatenate(Xa); Y_tr = np.concatenate(ya)
    vol_actual = (P1 + len(seqs_p)) / P1
    print(f"augmented train: {len(XI_tr)} rows ({vol_actual:.2f}x volume), weak pos {len(seqs_p)}, weak neg {len(seqs_n)}", flush=True)
    build_meta = {"n_raw_peak_summits": int(n_raw_peaks), "n_weak_target": int(n_weak_target),
                  "n_weak_pos": len(seqs_p), "n_weak_neg": len(seqs_n),
                  "volume_actual_multiple": vol_actual,
                  "peak_files": [a for a, _, _ in PEAKS[bio][1]],
                  "dedup": "greedy non-overlapping 1kb summit windows; benchmark-overlapping windows dropped"}
else:
    XI_tr = XI[tr]; Y_tr = Y[tr]; build_meta = {"n_weak_pos": 0, "n_weak_neg": 0,
                                                "volume_actual_multiple": 1.0}
    vol_actual = 1.0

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


va_idx, te_idx = np.where(va)[0], np.where(te)[0]


@torch.no_grad()
def predict(model, rows_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(rows_np), bs):
        xb = onehot(rows_np[i:i + bs]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


# ---------- ShallowCNN (exp-42 recipe), selection on benchmark val AUROC ----------
torch.manual_seed(0); np.random.seed(0)
model = ShallowCNN().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
tri = np.arange(len(XI_tr))
best, best_state, patience = -1, None, 0
rng = np.random.default_rng(0)
t0 = time.time()
for ep in range(EPOCHS):
    rng.shuffle(tri)
    for i in range(0, len(tri), BATCH):
        bi = tri[i:i + BATCH]
        xb = onehot(XI_tr[bi]).cuda(); yb = torch.from_numpy(Y_tr[bi]).float().cuda()
        flip = torch.rand(len(bi), device="cuda") < 0.5
        xb[flip] = rc(xb[flip])
        loss = F.binary_cross_entropy_with_logits(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    pv = predict(model, XI[va_idx])
    auc = fast_auc(Y[va_idx], pv)
    if auc > best:
        best, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience += 1
        if patience >= PATIENCE: break
model.load_state_dict(best_state)
pte_cnn = predict(model, XI[te_idx])
cnn = {"val_auc": best, "full_auc": fast_auc(yte, pte_cnn), "matched_auc": fast_auc(yte[MK], pte_cnn[MK]),
       "epochs_ran": ep + 1, "seconds": round(time.time() - t0, 1)}
print(f"ShallowCNN: val {best:.4f} full {cnn['full_auc']:.4f} matched {cnn['matched_auc']:.4f} ({cnn['seconds']}s)", flush=True)


# ---------- tuned 6-mer XGBoost (grid-42 protocol) ----------
def kmer_features(Xe, k=6):
    Xf = np.zeros((len(Xe), 4 ** k), dtype=np.float32)
    for rr in range(len(Xe)):
        a = Xe[rr].astype(np.int64); n = len(a) - k + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(k):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** k).astype(np.float32)
        Xf[rr] = c / max(c.sum(), 1)
    return Xf


t0 = time.time()
xgb_note = None
if len(XI_tr) > XGB_ROW_CAP:  # memory cap: rng-0 subsample for XGB only (CNN used all rows)
    xsel = np.random.default_rng(0).choice(len(XI_tr), XGB_ROW_CAP, replace=False)
    xgb_note = f"XGB rows subsampled to {XGB_ROW_CAP} of {len(XI_tr)} (rng 0)"
    Xx, Yx = XI_tr[xsel], Y_tr[xsel]
else:
    Xx, Yx = XI_tr, Y_tr
KM_tr = kmer_features(Xx)
KM_va = kmer_features(XI[va_idx]); KM_te = kmer_features(XI[te_idx])
dtr = xgb.QuantileDMatrix(KM_tr, Yx, max_bin=128)
dva = xgb.QuantileDMatrix(KM_va, Y[va_idx], ref=dtr, max_bin=128)
dte = xgb.QuantileDMatrix(KM_te, ref=dtr, max_bin=128)
srng = np.random.default_rng(2301); best = (None, None, None, None)


def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))


for i in range(XTRIALS):
    c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
         "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
         "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
         "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
    if SMOKE:
        c["min_child_weight"] = 1.0  # smoke row counts are below the full-range values
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
    if np.isfinite(bst.best_score) and (best[0] is None or bst.best_score > best[0]):
        best = (float(bst.best_score), i, c,
                bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)))
    print(f"  xgb trial {i}: val {bst.best_score:.4f} (best {best[1]})", flush=True)
assert best[3] is not None, "no xgb trial produced a finite validation score"
pte_xgb = best[3]
xgb_res = {"val_auc": best[0], "trial": best[1], "config": best[2], "full_auc": fast_auc(yte, pte_xgb),
           "matched_auc": fast_auc(yte[MK], pte_xgb[MK]), "seconds": round(time.time() - t0, 1),
           "n_train_rows": int(len(Xx)), "note": xgb_note}
print(f"XGB: val {best[0]:.4f} full {xgb_res['full_auc']:.4f} matched {xgb_res['matched_auc']:.4f} ({xgb_res['seconds']}s)", flush=True)

# ---------- per-cell window bootstrap of the matched AUROC (for the aggregate R1 slope) ----------
def boot_matched(pred):
    y, p = yte[MK], pred[MK]
    n = len(y); out = []
    brng = np.random.default_rng(0)
    for _ in range(B_BOOT):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        out.append(fast_auc(yy, p[ix]))
    out = np.array(out)
    return {"lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5))}


res = {"exp": 51, "biosample": bio, "volume": vol, "smoke": SMOKE,
       "build": build_meta, "n": {"benchmark_train": int(tr.sum()), "benchmark_val": int(va.sum()),
                                  "benchmark_test": int(te.sum()), "matched_test": int(MK.sum()),
                                  "augmented_train": int(len(XI_tr))},
       "cnn": cnn, "xgb": xgb_res,
       "cnn_matched_boot": boot_matched(pte_cnn), "xgb_matched_boot": boot_matched(pte_xgb),
       "gap_full_minus_matched": {"cnn": cnn["full_auc"] - cnn["matched_auc"],
                                  "xgb": xgb_res["full_auc"] - xgb_res["matched_auc"]},
       "rules": {"R1": "aggregate: matched AUROC rises with volume (positive slope, bootstrap "
                       "interval excluding 0) = scale helps; else H0",
                 "R2": "reported: full-minus-matched gap trajectory"}}
res["runtime_s"] = round(time.time() - T0, 1)
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp51_{bio}_{vol}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp51 {bio} {vol} results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
