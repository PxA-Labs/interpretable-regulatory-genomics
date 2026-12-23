"""Experiment 58 (per-class CIM decomposition, inference only).

Precommitted design and rules: docs/research/exp54_63_plans.md #58. This script reports per
biosample; no H rule beyond the null intervals.

Question: do PLS/pELS/dELS windows show class-plausible motif contributions?
Inference on the trained CIM fleet (exp-39 models, PxALabs/irg-cim-models, no retraining):
mean named (JASPAR-seeded) motif contribution z_m * w_m per cCRE class on the matched test
subset, with a class-label permutation null (1000 draws) per top motif.

cCRE classes are attached by joining each positive window to the biosample's ENCODE SCREEN cCRE
file (v2.1 table sources, docs/data/DATA_CARD.md: tcell ENCFF726XBE, k562 ENCFF464BRU,
gm12878 ENCFF590IMH; bed9+2, class = first comma-token of column 10) by cCRE midpoint containment
in the 1 kb window, max-overlap tie-break. All positives received exactly one class when checked
locally on k562 (7,932/7,932). Background = matched test negatives.

Pre-specified family checks (reported per class x biosample): promoter GC-box (JASPAR names
SP1-SP9 / KLF*), AP-1 (JUN/FOS), E-box (MYC/MAX/USF/TFE), and SPI1 by biosample x class.

Usage: python run.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878   LIMIT: optional per-split row cap (smoke only)
Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/jaspar
(PxALabs/irg-jaspar2024; matrix-ID -> gene-name map for the family checks).
Output: exp58_{bio}.json -> PxALabs/irg-cim-runs.
"""
import json, os, subprocess, sys, time, urllib.request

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
CCRE = {"tcell": "ENCFF726XBE", "k562": "ENCFF464BRU", "gm12878": "ENCFF590IMH"}
CLASSES = ["PLS", "pELS", "dELS"]
NPERM = 100 if SMOKE else 1000
TOPK = 10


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
mrows = np.where(te)[0][MK]
print(bio, "matched test windows:", len(mrows), flush=True)

# ---------- cCRE classes ----------
acc = CCRE[bio]
ccre_path = f"/tmp/{acc}.bed.gz"
if not os.path.exists(ccre_path):
    urllib.request.urlretrieve(f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz", ccre_path)
cc = pd.read_csv(ccre_path, sep="\t", header=None, usecols=[0, 1, 2, 9],
                 names=["chrom", "start", "end", "cls"], dtype={"chrom": str})
cc["primary"] = cc.cls.str.split(",").str[0]
cc["mid"] = (cc.start + cc.end) // 2
print(f"cCRE file {acc}: {len(cc):,} rows, classes {cc.primary.value_counts().head(6).to_dict()}", flush=True)

classes = np.full(len(d), "", dtype=object)
n_join = 0
for ch, g in cc.groupby("chrom"):
    wsel = np.where((d.chrom.values == ch) & (Y == 1))[0]
    if not len(wsel):
        continue
    g = g.sort_values("mid")
    mids = g.mid.values
    starts_, ends_ = g.start.values, g.end.values
    prim = g.primary.values
    for i in wsel:
        s0, e0 = d.start.values[i], d.end.values[i]
        lo = np.searchsorted(mids, s0, "right")
        hi = np.searchsorted(mids, e0, "left")
        if hi <= lo:
            continue
        cands = np.arange(lo, hi)
        ov = np.minimum(e0, ends_[cands]) - np.maximum(s0, starts_[cands])
        classes[i] = prim[cands[np.argmax(ov)]]
        n_join += 1
n_pos = int(((Y[te] == 1) & MK).sum())
print(f"positives joined to a cCRE class: {n_join} of {int((Y == 1).sum())} positives "
      f"(matched positives {n_pos})", flush=True)
cls_m = classes[mrows]  # class per matched test window ("" = background/negative/unjoined)

# ---------- CIM fleet inference ----------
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


def rc_onehot(x):
    return x[:, [3, 2, 1, 0], :].flip(dims=[2])


OH = torch.eye(5)


def onehot(idx_np):
    t = torch.from_numpy(idx_np).long()
    return OH[t][:, :, :4].permute(0, 2, 1).float()


# JASPAR matrix ID -> gene name (the MEME MOTIF lines carry "MOTIF <id> <name>"); the CIM meta
# stores matrix IDs, but the pre-specified family checks are defined on gene names
id2name = {}
with open("/input/jaspar/jaspar2024_core_vert_nr.meme") as fh:
    for line in fh:
        if line.startswith("MOTIF ") and len(line.split()) >= 3:
            parts = line.split()
            id2name[parts[1]] = parts[2]
assert len(id2name) > 100, "MEME id->name parse failed"
print(f"JASPAR id->name map: {len(id2name)} motifs", flush=True)

contrib = []  # per seed: (n_matched, n_motifs) linear contributions
names = None  # gene names of the seeded (named) motifs, in filter order
for seed in SEEDS:
    w = hf_hub_download("PxALabs/irg-cim-models", f"{bio}_full_seed{seed}.safetensors", repo_type="model")
    mj = hf_hub_download("PxALabs/irg-cim-models", f"{bio}_full_seed{seed}_meta.json", repo_type="model")
    meta = json.load(open(mj))
    if names is None:
        names = [id2name.get(mid, mid) for mid in meta.get("seed_jaspar_ids", [])]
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
            out.append((z * m.w).cpu())
    contrib.append(torch.cat(out).numpy())
    del m
    torch.cuda.empty_cache()
    print(f"CIM seed {seed}: contributions {contrib[-1].shape}", flush=True)
C = np.mean(contrib, axis=0)  # seed-mean contributions (n_matched, 128)
NS = len(names)  # named (JASPAR-seeded) motifs = first NS
print(f"seed-mean contributions {C.shape}, {NS} named motifs", flush=True)

# ---------- per-class means + permutation null ----------
y_m = Y[mrows]
is_pos = y_m == 1
groups = {c: (cls_m == c) & is_pos for c in CLASSES}
groups["background"] = y_m == 0
other = is_pos & ~np.isin(cls_m, CLASSES)
n_per_class = {c: int(g.sum()) for c, g in groups.items()}
n_per_class["other_positive"] = int(other.sum())
print("per-class matched-test counts:", n_per_class, flush=True)

pos_idx = np.where(is_pos)[0]
cls_pos = cls_m[pos_idx]
bg_mean = C[y_m == 0].mean(axis=0)  # background reference (fixed)
class_mean = {c: C[g].mean(axis=0) for c, g in groups.items()}

# top motifs per class: by |seed-mean named contribution|, plus pre-specified families
FAMILIES = {
    "gc_box_sp_klf": lambda nm: any(nm.startswith(f"SP{k}") for k in range(1, 10)) or nm.startswith("KLF"),
    "ap1": lambda nm: ("JUN" in nm) or ("FOS" in nm),
    "ebox": lambda nm: any(k in nm for k in ("MYC", "MAX", "USF", "TFE")),
    "spi1": lambda nm: "SPI1" in nm,
}
fam_members = {f: [i for i, nm in enumerate(names) if nm and f_(nm)] for f, f_ in FAMILIES.items()}

top_per_class = {}
for c in CLASSES:
    order = np.argsort(-np.abs(class_mean[c][:NS]))[:TOPK]
    top_per_class[c] = [int(i) for i in order]

report_motifs = sorted({i for c in CLASSES for i in top_per_class[c]} |
                       {i for f in fam_members.values() for i in f})

# permutation null: shuffle class labels among matched positives (background fixed), NPERM draws
rng = np.random.default_rng(0)
Cpos = C[pos_idx]  # contributions of matched positives
out_null = {}
for c in CLASSES:
    min_class = 10 if not SMOKE else 1  # smoke only checks plumbing; the null needs >=10
    assert groups[c].sum() >= min_class, f"too few matched {c} positives ({groups[c].sum()}) for a null"
    means = np.empty((NPERM, C.shape[1]))
    lab = cls_pos.copy()
    for b in range(NPERM):
        rng.shuffle(lab)
        means[b] = Cpos[lab == c].mean(axis=0)
    out_null[c] = means

res = {"biosample": bio, "smoke": SMOKE, "n_matched_test": int(len(mrows)),
       "per_class_counts": n_per_class,
       "class_mean_contribution": {}, "perm_null": {}, "top_motifs_per_class": {}}
for c in CLASSES:
    cm = class_mean[c]
    res["class_mean_contribution"][c] = {names[i]: float(cm[i]) for i in report_motifs if i < NS}
    res["class_mean_contribution"][c]["__background__"] = {names[i]: float(bg_mean[i]) for i in report_motifs if i < NS}
    res["perm_null"][c] = {}
    for i in report_motifs:
        if i >= NS:
            continue
        obs = float(cm[i])
        null = out_null[c][:, i]
        res["perm_null"][c][names[i]] = {
            "obs_mean": obs,
            "null_mean_lo": float(np.percentile(null, 2.5)), "null_mean_hi": float(np.percentile(null, 97.5)),
            "p_two_sided": float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean()),
            "class_minus_background": obs - float(bg_mean[i]),
        }
    res["top_motifs_per_class"][c] = [{"index": int(i), "jaspar": names[i],
                                        "mean": float(cm[i])} for i in top_per_class[c]]

# pre-specified family summaries per class x biosample
fam_summary = {}
for fam, members in fam_members.items():
    fam_summary[fam] = {"n_named_members": len(members)}
    for c in CLASSES:
        if members:
            vals = {names[i]: float(class_mean[c][i]) for i in members}
            obs = float(np.mean([class_mean[c][i] for i in members]))
            null = np.mean(out_null[c][:, members], axis=1)
            fam_summary[fam][c] = {"members": vals, "mean": obs,
                                   "null_lo": float(np.percentile(null, 2.5)),
                                   "null_hi": float(np.percentile(null, 97.5))}
        else:
            fam_summary[fam][c] = None
res["families"] = fam_summary
res["spi1_check"] = {c: (fam_summary["spi1"][c]["mean"] if fam_summary["spi1"].get(c) else None) for c in CLASSES}

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}exp58_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp58 {bio}" + (" (smoke)" if SMOKE else ""))
print("per-class top motifs:", json.dumps(res["top_motifs_per_class"], indent=1)[:1200], flush=True)
print("DONE", flush=True)
