"""Experiment 65 (negative-set contamination): quantify three leakage routes and re-estimate AUROCs.

Precommitted design and rules: docs/research/exp64_67_plans.md #65. This script quantifies and
reports per biosample; the threats-section verdict (which route is the largest) is read off the
reported deltas after all runs. R1 is descriptive: AUROC delta per route, per model, per biosample,
reported with 95% bootstrap intervals; no H rule.

Usage: python routes.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional per-split row cap (smoke only; never full)

Routes (flagged windows are TEST NEGATIVES; evaluation-only removal, models are not retrained):
  (i)  label overlap: negatives overlapping (>=1 bp) any positive window of the other two
       biosamples (their full tables, all splits - cCRE status is not split-dependent).
  (ii) 8-mer spectrum similarity: cosine similarity of each window's 8-mer frequency spectrum to
       the TRAIN-positive centroid of its own biosample (streamed, never materialised); a negative
       is flagged if its cosine >= the 5th percentile of the TRAIN positives' own cosines
        (distribution-matched threshold, no arbitrary constant). Reported beyond the benchmark's
        max_train_jaccard > 0.3 flag (overlap of the two flag sets is reported).
  (iii) annotation leakage, union of three sub-routes:
        a. ENCODE cCRE registry V4 overlap: ENCFF966IIM.bed.gz (md5 596770896e0669efcfffdc41e4601ee0,
           ENCODE analysis ENCAN009FVN; 2,348,853 elements) - candidate enhancers/promoters of ANY
           biosample.
        b. DNase peaks of the exp-41 pinned DNase experiments (union of the released 'peaks'
           bed.gz files; NOTE: these experiments' peak calls are BED not narrowPeak format - the
           closest faithful variant of "the pinned experiment's narrowPeaks"; md5-verified):
             tcell  ENCSR400YJR: ENCFF524ZRE ENCFF550EQD ENCFF007AMT ENCFF666EWA
             k562   ENCSR500NAJ: ENCFF795OZT ENCFF703TEZ
             gm12878 ENCSR581CCT: ENCFF384OTX ENCFF647XPG ENCFF486VDW ENCFF712BGL ENCFF129HFG ENCFF849NFR
        c. repeat-rich negatives: repeat fraction >= 0.4 (the repo's own "repeat-rich" stratum,
           docs/results/repeat_control.md) from PxALabs/irg-repeat-coverage (any-overlap at >0.4
           is reported too; ~77% of negatives touch a repeat, so >0 is not a usable route cut).
       Sub-route removals are additionally reported as point deltas.

Re-estimation: for each route, flagged test negatives are removed, the GC+CpG 8x8 matched mask is
recomputed on the survivors, and the matched AUROC is re-estimated for the three fleets:
  tuned 6-mer XGBoost (32-trial validation search, retrained in-job, exp-39 protocol),
  ShallowCNN f128 seed 0 ({bio}_grid42_cnn_f128_seed0.safetensors from the Hub if present, else
  retrained in-job with the grid-42 protocol),
  CIM (exp-39 {bio}_full_seed0.safetensors, loaded from the Hub).
Paired bootstrap (B=2000, seed 0) resamples the full test set with replacement and re-applies each
route's removal and matched mask per replicate.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/rep (PxALabs/irg-repeat-coverage).
Model weights are pulled from PxALabs/irg-cim-models with hf_hub_download.
Outputs: result JSON -> PxALabs/irg-cim-runs as contamination65_{bio}[_smoke].json.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "torch", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
MODELS_REPO, RUNS_REPO = "PxALabs/irg-cim-models", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
api = HfApi(token=tokn)
N_MOTIFS, WIDTH, N_SEEDED, RANK = 128, 19, 64, 8
NF, KW = 128, 15
BATCH, EPOCHS, PATIENCE, LR, WD = 256, 60, 8, 1e-3, 0.01
XGB_TRIALS = 4 if SMOKE else 32
BOOT = 2000
REPEAT_CUT = 0.4
CCRE_ACC, CCRE_MD5 = "ENCFF966IIM", "596770896e0669efcfffdc41e4601ee0"
PEAKS = {  # exp-41 pinned DNase experiment -> released bed 'peaks' files (accession, md5)
    "tcell":   [("ENCFF524ZRE", "b408c68b399bd53caaed3cff6a09694c"), ("ENCFF550EQD", "2adee65449f8ee0b8dcc09049bb9a799"),
                ("ENCFF007AMT", "a8996aa6ae9453503ee15537cd6a361b"), ("ENCFF666EWA", "d6b6bc526d1adcc09dbe22e70edfbc09")],
    "k562":    [("ENCFF795OZT", "dd46a065cfacc2361df25d040bcb8d72"), ("ENCFF703TEZ", "73890592cce90e786eb64ca9c7023419")],
    "gm12878": [("ENCFF384OTX", "cfa5c7cee0bc97e994bd9f26ae4bfb63"), ("ENCFF647XPG", "ddd967016bc070826423794187c15786"),
                ("ENCFF486VDW", "80701707d9ec0ef0a478a6fd8d030347"), ("ENCFF712BGL", "aab35dc9f65b318b6fa1ed74d56d77c5"),
                ("ENCFF129HFG", "148bb905bdd66c1216dc462dcc44ad61"), ("ENCFF849NFR", "386040ca786e3b04e9dc5be7f7986d82")],
}


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def download_check(url, path, want_md5):
    if os.path.exists(path) and md5sum(path) == want_md5:
        print(f"{os.path.basename(path)}: cached, md5 ok", flush=True)
        return path
    print(f"downloading {url}", flush=True)
    urllib.request.urlretrieve(url, path)
    got = md5sum(path)
    if got != want_md5:
        raise SystemExit(f"MD5 MISMATCH for {path}: expected {want_md5}, got {got} - aborting")
    print(f"{os.path.basename(path)}: md5 ok", flush=True)
    return path


def merge_intervals(chroms, starts, ends):
    """-> {chrom: (starts, ends) of merged, sorted, disjoint intervals} for fast overlap queries."""
    out = {}
    for c in np.unique(chroms):
        m = chroms == c
        s, e = starts[m].astype(np.int64), ends[m].astype(np.int64)
        order = np.lexsort((e, s))
        s, e = s[order], e[order]
        run_max = np.maximum.accumulate(e)
        is_new = np.concatenate([[True], s[1:] > run_max[:-1]])
        grp_last = np.where(is_new)[0]
        grp_last = np.append(grp_last[1:] - 1, len(e) - 1)
        out[c] = (s[is_new], run_max[grp_last])
    return out


def overlap_any(merged, chroms, starts, ends):
    """Boolean: does interval (chrom,start,end) overlap any merged interval? 0-based half-open."""
    res = np.zeros(len(chroms), dtype=bool)
    for c, (ms, me) in merged.items():
        m = chroms == c
        if not m.any():
            continue
        j = np.searchsorted(me, starts[m], side="right")     # first merged interval with end > s
        res[m] = (j < len(ms)) & (ms[np.minimum(j, len(ms) - 1)] < ends[m])
    return res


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


def cpg_oe(ss):
    out = np.zeros(len(ss), dtype=np.float32)
    for i, s in enumerate(ss):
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


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


MK = matched_mask(gc[te], oe[te], Y[te]); yte = Y[te]
tei = np.where(te)[0]
print(bio, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "matched", MK.sum(), flush=True)

# ---------- route flags on test rows ----------
FLAGS = {}
test_ch, test_s, test_e = d.chrom.values[te], d.start.values[te], d.end.values[te]
test_neg = ~yte.astype(bool)

# (i) label overlap: positives of the other two biosamples (full tables)
other = [b for b in ("tcell", "k562", "gm12878") if b != bio]
oth_pos = []
for obio in other:
    do = pd.read_parquet(f"/input/win/{obio}_gc_matched.parquet", columns=["chrom", "start", "end", "label_binary"])
    po = do[do.label_binary.values == 1]
    oth_pos.append((po.chrom.values, po.start.values.astype(np.int64), po.end.values.astype(np.int64)))
    print(f"route i: {obio} positives: {len(po)}", flush=True)
fl = np.zeros(len(yte), dtype=bool)
for ch, st, en in oth_pos:
    fl |= overlap_any(merge_intervals(ch, st, en), test_ch, test_s.astype(np.int64), test_e.astype(np.int64))
FLAGS["i_label_overlap"] = fl & test_neg
# also quantify over ALL splits' negatives (continuity with run 13's number)
allfl = np.zeros(len(d), dtype=bool)
allch, alls, alle = d.chrom.values, d.start.values.astype(np.int64), d.end.values.astype(np.int64)
for ch, st, en in oth_pos:
    allfl |= overlap_any(merge_intervals(ch, st, en), allch, alls, alle)
allfl &= (Y == 0)
print(f"route i: test negs flagged {FLAGS['i_label_overlap'].mean():.4f}; all-split negs {allfl.mean():.4f}", flush=True)

# (ii) 8-mer spectrum similarity vs the train-positive centroid (streamed in chunks: low memory)
def spec8_chunk(rows):
    """(len(rows), 65536) float32 normalised 8-mer frequency spectra for a small chunk of rows."""
    out = np.zeros((len(rows), 4 ** 8), dtype=np.float32)
    for i, rix in enumerate(rows):
        a = XI[rix].astype(np.int64); n = len(a) - 8 + 1
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for j in range(8):
            seg = a[j:j + n]; ok &= seg < 4; idx = idx * 4 + np.where(seg < 4, seg, 0)
        c = np.bincount(idx[ok], minlength=4 ** 8).astype(np.float32)
        out[i] = c / max(c.sum(), 1)
    return out


t0 = time.time()
tri_pos = np.where(tr & (Y == 1))[0]
cent = np.zeros(4 ** 8, dtype=np.float64)
CH = 512
for i in range(0, len(tri_pos), CH):  # pass 1: centroid of train-positive spectra
    cent += spec8_chunk(tri_pos[i:i + CH]).sum(axis=0)
cent /= np.linalg.norm(cent)
cos_tr_pos = np.empty(len(tri_pos), dtype=np.float32)
for i in range(0, len(tri_pos), CH):  # pass 2: train positives' own cosines
    cos_tr_pos[i:i + CH] = spec8_chunk(tri_pos[i:i + CH]) @ cent
thr = float(np.percentile(cos_tr_pos, 5))
cos_test = np.empty(len(yte), dtype=np.float32)
for i in range(0, len(tei), CH):  # test windows
    cos_test[i:i + CH] = spec8_chunk(tei[i:i + CH]) @ cent
fl = (cos_test >= thr)
FLAGS["ii_8mer_spectrum"] = fl & test_neg
print(f"route ii: 8-mer cos train-pos median {np.median(cos_tr_pos):.4f}, thr(p5) {thr:.4f}; "
      f"test pos median {np.median(cos_test[yte==1]):.4f} test neg median {np.median(cos_test[yte==0]):.4f}; "
      f"negs flagged {FLAGS['ii_8mer_spectrum'].mean():.4f} ({time.time()-t0:.0f}s)", flush=True)
jac = d.max_train_jaccard.values[te] > 0.3
print(f"jaccard>0.3 flag: negs {np.mean(jac[yte==0]):.4f}; overlap with route ii flags: "
      f"{np.mean(FLAGS['ii_8mer_spectrum'][jac & test_neg]):.3f} of jaccard-flagged also ii-flagged", flush=True)

# (iii) annotation leakage
# a. cCRE registry V4
t0 = time.time()
reg = download_check(f"https://www.encodeproject.org/files/{CCRE_ACC}/@@download/{CCRE_ACC}.bed.gz",
                     f"{CCRE_ACC}.bed.gz", CCRE_MD5)
rc = pd.read_csv(reg, sep="\t", header=None, comment="#", usecols=[0, 1, 2],
                 names=["chrom", "start", "end"], dtype={"chrom": str})
merged_reg = merge_intervals(rc.chrom.values, rc.start.values.astype(np.int64), rc.end.values.astype(np.int64))
del rc
fl_reg = overlap_any(merged_reg, test_ch, test_s.astype(np.int64), test_e.astype(np.int64))
print(f"route iii-a cCRE registry: test negs overlapping {fl_reg[test_neg].mean():.4f} ({time.time()-t0:.0f}s)", flush=True)
# b. DNase peaks of the exp-41 pinned experiment (union of released peaks files)
t0 = time.time()
fl_pk = np.zeros(len(yte), dtype=bool)
for acc, md in PEAKS[bio]:
    p = download_check(f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz", f"{acc}.bed.gz", md)
    pk = pd.read_csv(p, sep="\t", header=None, comment="#", usecols=[0, 1, 2],
                     names=["chrom", "start", "end"], dtype={"chrom": str})
    fl_pk |= overlap_any(merge_intervals(pk.chrom.values, pk.start.values.astype(np.int64), pk.end.values.astype(np.int64)),
                         test_ch, test_s.astype(np.int64), test_e.astype(np.int64))
    del pk
print(f"route iii-b DNase peaks: test negs overlapping {fl_pk[test_neg].mean():.4f} ({time.time()-t0:.0f}s)", flush=True)
# c. repeat-rich negatives (rep_frac >= 0.4, the repo's repeat-rich stratum)
rf = pd.read_parquet("/input/rep/repeat_fractions.parquet")
rf = rf[(rf.biosample == bio) & (rf.negative_strategy == "gc_matched")]
rfd = d[["id"]].merge(rf[["id", "rep_frac"]], on="id", how="left")
assert rfd.rep_frac.notna().all(), "repeat fractions do not cover all windows"
fl_rep = (rfd.rep_frac.values[te] >= REPEAT_CUT)
print(f"route iii-c repeats: test negs rep_frac>0 {(rfd.rep_frac.values[te] > 0)[test_neg].mean():.4f}, "
      f">={REPEAT_CUT} {fl_rep[test_neg].mean():.4f}", flush=True)
FLAGS["iii_annotation_union"] = (fl_reg | fl_pk | fl_rep) & test_neg
FLAGS["iii_a_ccre_registry"] = fl_reg & test_neg
FLAGS["iii_b_dnase_peaks"] = fl_pk & test_neg
FLAGS["iii_c_repeat_rich"] = fl_rep & test_neg

# ---------- models (same fleet as exp 64) ----------
OH = torch.eye(5)


def onehot(a):
    t = torch.from_numpy(np.ascontiguousarray(a)).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


def rc(x): return x[:, [3, 2, 1, 0], :].flip(dims=[2])


class ShallowCNN(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, KW, padding=KW // 2)
        self.fc = nn.Linear(nf, 1)

    def forward(self, x):
        s = self.conv(x)
        h = F.relu(torch.maximum(s, self.conv(rc(x)).flip(dims=[2]))).max(dim=2).values
        return self.fc(h).squeeze(-1)


class CIM(nn.Module):
    def __init__(self):
        super().__init__()
        self.motif = nn.Conv1d(4, N_MOTIFS, WIDTH, bias=True)
        self.register_buffer("seed_anchor", torch.zeros(N_SEEDED, 4, WIDTH))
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
        return self.bias + (z @ self.w) + (((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1))


@torch.no_grad()
def predict_torch(model, idx_np, bs=2048):
    model.eval(); out = []
    for i in range(0, len(idx_np), bs):
        xb = onehot(XI[idx_np[i:i + bs]]).cuda()
        out.append(0.5 * (torch.sigmoid(model(xb)) + torch.sigmoid(model(rc(xb)))).cpu())
    model.train(); return torch.cat(out).numpy()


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


cim = CIM()
cim.load_state_dict(load_file(hf_hub_download(MODELS_REPO, f"{bio}_full_seed0.safetensors", token=tokn)), strict=True)
cim.cuda().eval()
cnn_source = "hub"
try:
    cnn = ShallowCNN(NF)
    cnn.load_state_dict(load_file(hf_hub_download(MODELS_REPO, f"{bio}_grid42_cnn_f128_seed0.safetensors", token=tokn)), strict=True)
    cnn.cuda().eval()
except Exception as e:
    print(f"grid-42 f128 seed-0 model not on the Hub ({repr(e)[:120]}); retraining in-job", flush=True)
    cnn_source = "retrained_in_job"
    torch.manual_seed(0); np.random.seed(0)
    cnn = ShallowCNN(NF).cuda()
    opt = torch.optim.AdamW(cnn.parameters(), lr=LR, weight_decay=WD)
    tri, vai = np.where(tr)[0], np.where(va)[0]
    ep_cap, pa_cap = (3, 2) if SMOKE else (EPOCHS, PATIENCE)
    bestv, best_state, patience = -1, None, 0
    rng = np.random.default_rng(0)
    for ep in range(ep_cap):
        rng.shuffle(tri)
        for i in range(0, len(tri), BATCH):
            bi = tri[i:i + BATCH]
            xb = onehot(XI[bi]).cuda(); yb = torch.from_numpy(Y[bi]).float().cuda()
            flip = torch.rand(len(bi), device="cuda") < 0.5
            xb[flip] = rc(xb[flip])
            loss = F.binary_cross_entropy_with_logits(cnn(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict_torch(cnn, vai)
        auc = fast_auc(Y[vai], pv)
        if auc > bestv: bestv, patience, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in cnn.state_dict().items()}
        else:
            patience += 1
            if patience >= pa_cap: break
    cnn.load_state_dict(best_state); cnn.cuda().eval()

KM = kmer_features(XI)
dtr = xgb.QuantileDMatrix(KM[tr], Y[tr], max_bin=128)
dva = xgb.QuantileDMatrix(KM[va], Y[va], ref=dtr, max_bin=128)
dte_ = xgb.QuantileDMatrix(KM[te], ref=dtr, max_bin=128)
srng = np.random.default_rng(2301); best = (-1, None, None); t0 = time.time()


def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))


for i in range(XGB_TRIALS):
    c = {"max_depth": int(srng.integers(3, 11)), "learning_rate": loguni(srng, 0.03, 0.3),
         "subsample": float(srng.uniform(0.5, 1.0)), "colsample_bytree": loguni(srng, 0.05, 0.6),
         "min_child_weight": loguni(srng, 1, 30), "reg_lambda": loguni(srng, 0.5, 100),
         "reg_alpha": loguni(srng, 1e-3, 10), "gamma": loguni(srng, 1e-3, 1.0)}
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
         "seed": 1000 + i, "max_bin": 128, **c}
    bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
    if bst.best_score > best[0]:
        best = (float(bst.best_score), i, bst)
del KM, dva
print(f"xgb6: best val AUC {best[0]:.4f} (trial {best[1]}) in {time.time()-t0:.0f}s", flush=True)

PRED = {"xgb6": best[2].predict(dte_, iteration_range=(0, int(best[2].best_iteration) + 1)),
        "cnn": predict_torch(cnn, tei),
        "cim": predict_torch(cim, tei)}
print({m: round(fast_auc(yte[MK], PRED[m][MK]), 4) for m in PRED}, "(baseline matched)", flush=True)

# ---------- re-estimate AUROCs per route ----------
ROUTES = ["i_label_overlap", "ii_8mer_spectrum", "iii_annotation_union"]
SUBROUTES = ["iii_a_ccre_registry", "iii_b_dnase_peaks", "iii_c_repeat_rich"]


def route_after(route):
    """Remove flagged negatives; recompute matched mask on survivors; return row indices + mask."""
    keep = ~FLAGS[route]
    rows = np.where(keep)[0]
    mkr = matched_mask(gc[te][rows], oe[te][rows], yte[rows])
    return rows, mkr


RES = {"biosample": bio, "smoke": SMOKE,
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "matched_test": int(MK.sum())},
       "models": {"cnn": {"source": cnn_source}, "cim": {"source": "hub_exp39_full_seed0"},
                  "xgb6": {"source": "retrained_exp39_protocol", "val_auc": best[0], "trial": best[1]}},
       "route_quantification": {
           "i_label_overlap": {"test_negs_flagged": float(FLAGS["i_label_overlap"].mean()),
                               "all_split_negs_flagged": float(allfl.mean())},
           "ii_8mer_spectrum": {"cos_threshold_train_pos_p5": thr,
                                 "test_pos_cos_median": float(np.median(cos_test[yte == 1])),
                                 "test_neg_cos_median": float(np.median(cos_test[yte == 0])),
                                 "test_negs_flagged": float(FLAGS["ii_8mer_spectrum"].mean()),
                                 "jaccard_gt_0.3_negs": float(np.mean(jac[yte == 0])),
                                 "jaccard_flagged_also_ii_flagged": float(np.mean(FLAGS["ii_8mer_spectrum"][jac & test_neg])) if (jac & test_neg).any() else None},
           "iii_annotation_union": {"test_negs_flagged": float(FLAGS["iii_annotation_union"].mean())},
           "iii_a_ccre_registry": {"test_negs_flagged": float(FLAGS["iii_a_ccre_registry"].mean()),
                                   "source": f"ENCODE {CCRE_ACC} (V4 registry)"},
           "iii_b_dnase_peaks": {"test_negs_flagged": float(FLAGS["iii_b_dnase_peaks"].mean()),
                                 "source": f"exp-41 pinned DNase experiment released peaks: {[a for a, _ in PEAKS[bio]]}"},
           "iii_c_repeat_rich": {"test_negs_flagged": float(FLAGS["iii_c_repeat_rich"].mean()),
                                  "cut": REPEAT_CUT, "test_negs_any_repeat": float(((rfd.rep_frac.values[te] > 0) & test_neg).mean())},
           "pos_windows_of_other_bios": {ob: int(len(ch)) for ob, (ch, _, _) in zip(other, oth_pos)},
       },
       "baseline": {}, "routes": {}}

for m in PRED:
    RES["baseline"][m] = {"full_auc": fast_auc(yte, PRED[m]), "matched_auc": fast_auc(yte[MK], PRED[m][MK]),
                          "n_matched": int(MK.sum())}

for route in ROUTES + SUBROUTES:
    rows, mkr = route_after(route)
    entry = {"n_test_removed": int(FLAGS[route].sum()), "n_after": int(len(rows)), "n_matched_after": int(mkr.sum())}
    for m in PRED:
        entry[m] = {"matched_auc_after": fast_auc(yte[rows][mkr], PRED[m][rows][mkr]),
                    "delta_vs_baseline": fast_auc(yte[rows][mkr], PRED[m][rows][mkr]) - RES["baseline"][m]["matched_auc"]}
    RES["routes"][route] = entry
    print(route, "removed", entry["n_test_removed"], "matched_after", entry["n_matched_after"],
          {m: round(entry[m]["delta_vs_baseline"], 4) for m in PRED}, flush=True)

# paired bootstrap (routes only): resample full test set, re-apply removal + matched mask
t0 = time.time()
brng = np.random.default_rng(0)
boot = {route: {m: [] for m in PRED} for route in ROUTES}
mk_full = MK
gc_te, oe_te = gc[te], oe[te]
for b in range(BOOT):
    ix = brng.integers(0, len(yte), len(yte))
    yy = yte[ix]
    if yy.min() == yy.max():
        continue
    mkr_full = mk_full[ix]
    for m in PRED:
        pp = PRED[m][ix]
        if yy[mkr_full].min() == yy[mkr_full].max():
            continue
        base = fast_auc(yy[mkr_full], pp[mkr_full])
        for route in ROUTES:
            keep = ~FLAGS[route][ix]
            if keep.sum() < 100 or (yy[keep].min() == yy[keep].max()):
                continue
            gct, oet, yyt = gc_te[ix[keep]], oe_te[ix[keep]], yy[keep]
            mr = matched_mask(gct, oet, yyt)
            if mr.sum() < 50 or (yyt[mr].min() == yyt[mr].max()):
                continue
            boot[route][m].append(fast_auc(yyt[mr], pp[keep][mr]) - base)
    if (b + 1) % 500 == 0:
        print(f"bootstrap {b+1}/{BOOT} ({time.time()-t0:.0f}s)", flush=True)
for route in ROUTES:
    for m in PRED:
        arr = np.array(boot[route][m])
        RES["routes"][route][m]["delta_lo95"] = float(np.percentile(arr, 2.5)) if len(arr) else None
        RES["routes"][route][m]["delta_hi95"] = float(np.percentile(arr, 97.5)) if len(arr) else None
        RES["routes"][route][m]["boot_reps"] = int(len(arr))
# which route is the largest (per model, by point delta)
RES["largest_route_by_model"] = {m: max(ROUTES, key=lambda rt: RES["routes"][rt][m]["delta_vs_baseline"]) for m in PRED}

jdump(RES, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}contamination65_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp65 contamination routes {bio}{' smoke' if SMOKE else ''}")
print(json.dumps(RES["largest_route_by_model"], indent=1), flush=True)
print("DONE", flush=True)
