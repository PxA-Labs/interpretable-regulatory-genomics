# %% [markdown]
# # 26a - 8-mer Jaccard clusters, cluster-disjoint split, and validation against alignment (CPU; part of experiment W3.3, notebook 26)
#
# Companion to notebook 26 (hypotheses H1/H0/H2 and decision rule are in its header and copied here unchanged).
#  * Similarity: Jaccard of canonical 8-mer sets of 1 kb windows, exact all-pairs per biosample. Edge when Jaccard >= tau; clusters = connected components.
#  * tau grid {0.03, 0.05, 0.10, 0.20}; PRIMARY tau = lowest grid value with largest component <= 10% of windows (else 0.20, flagged).
#  * Clusters go wholly to one split (largest first, to the split with the largest remaining deficit vs the chromosome-split sizes); asserted no edge >= tau crosses splits.
#  * Validation on a random 4,000-window GM12878 sample: minimap2 via mappy (k=11, w=5) all-vs-all, and Biopython Smith-Waterman on a stratified pair sample.
#    Alignment-supported pair = aligned block >= 100 bp and identity >= 0.70.
#  * H2 (measure usable as homology proxy): at primary tau, >= 50% of Jaccard-defined sampled pairs alignment-supported (precision) AND >= 50% of minimap2-supported pairs
#    have Jaccard >= tau (recall). Otherwise "not validated against alignment".
# CPU only; internet on only to pip install mappy (no data is sent anywhere).

# %%
import glob, json, os, subprocess, sys, time, warnings
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
BIOS = ["tcell", "k562", "gm12878"]
TAUS = [0.03, 0.05, 0.10, 0.20]
FLOOR = min(TAUS)
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
m = glob.glob("/kaggle/input/**/tcell_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
NPROC = os.cpu_count() or 2
print("smoke", SMOKE, "cpus", NPROC, "data", DATA)

# %% [markdown]
# ## Canonical 8-mer sets

# %%
K = 8
LUT = np.full(256, -1, dtype=np.int64)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i
ALL = np.arange(4**K)
RC = np.zeros(4**K, dtype=np.int64)
tmp = ALL.copy()
for _ in range(K):  # reverse complement of the integer-coded k-mer
    RC = RC * 4 + (3 - tmp % 4)
    tmp //= 4
CANON = np.minimum(ALL, RC)
_u, CANON_IDX = np.unique(CANON, return_inverse=True)  # compact ids 0..32895
NFEAT = len(_u)
print("canonical 8-mers", NFEAT)


def kmer_set_ids(s):
    a = LUT[np.frombuffer(s.encode(), dtype=np.uint8)]
    n = len(a) - K + 1
    idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
    for j in range(K):
        seg = a[j : j + n]
        ok &= seg >= 0
        idx = idx * 4 + np.where(seg >= 0, seg, 0)
    return np.unique(CANON_IDX[idx[ok]]).astype(np.int32)


def binary_csr(seqs):
    ids = [kmer_set_ids(s) for s in seqs]
    ptr = np.concatenate([[0], np.cumsum([len(i) for i in ids])])
    return sp.csr_matrix((np.ones(ptr[-1], dtype=np.float32), np.concatenate(ids), ptr), shape=(len(seqs), NFEAT))


# unit test of the canonicalisation: a sequence and its reverse complement have identical sets
_s = "ACGTTGCAAGGCTTAACCGGATATCGCGAT" * 3
_rc = _s[::-1].translate(str.maketrans("ACGT", "TGCA"))
assert np.array_equal(kmer_set_ids(_s), kmer_set_ids(_rc)), "canonical k-mer sets differ between a sequence and its reverse complement"
print("canonical-set test passed")

# %% [markdown]
# ## Exact all-pairs Jaccard (edges >= floor)

# %%
_G = {}


def _chunk(args):
    i0, i1 = args
    B, BT, n = _G["B"], _G["BT"], _G["n"]
    P = (B[i0:i1] @ BT).tocoo()
    r, c, v = P.row + i0, P.col, P.data
    keep = c > r
    r, c, v = r[keep], c[keep], v[keep]
    j = v / (n[r] + n[c] - v)
    k2 = j >= FLOOR
    return r[k2].astype(np.int32), c[k2].astype(np.int32), j[k2].astype(np.float32)


def all_edges(B, chunk=300):
    n = np.asarray(B.sum(1)).ravel().astype(np.float32)
    _G.update(B=B, BT=B.T.tocsr(), n=n)
    jobs = [(i, min(i + chunk, B.shape[0])) for i in range(0, B.shape[0], chunk)]
    if B.shape[0] < 3000 or NPROC < 2:
        res = [_chunk(j) for j in jobs]
    else:
        with mp.get_context("fork").Pool(NPROC) as pool:
            res = pool.map(_chunk, jobs, chunksize=1)
    return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res]))


def components(N, ei, ej, ev, tau):
    k = ev >= tau
    g = sp.coo_matrix((np.ones(k.sum(), dtype=np.int8), (ei[k], ej[k])), shape=(N, N))
    return connected_components(g, directed=False)[1]


def assign_clusters(lab, targets, seed=0):
    """Whole clusters to one split, largest first, to the split with the largest remaining deficit."""
    rng = np.random.default_rng(seed)
    sizes = np.bincount(lab)
    order = np.lexsort((rng.random(len(sizes)), -sizes))
    names = list(targets)
    remaining = dict(targets)
    out = np.empty(len(sizes), dtype=object)
    for c in order:
        s = max(names, key=lambda x: remaining[x])
        out[c] = s
        remaining[s] -= sizes[c]
    return out[lab]


# %% [markdown]
# ## Build clusters and the cluster-disjoint split per biosample

# %%
STATS, FRAMES = [], {}
PRIMARY = {}
for b in BIOS:
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet")
    if SMOKE:
        d = d.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 1500), random_state=0)).reset_index(drop=True)
    d = d.reset_index(drop=True)
    N = len(d)
    t1 = time.time()
    B = binary_csr(d.sequence.tolist())
    ei, ej, ev = all_edges(B)
    print(f"[{time.time()-T0:.0f}s] {b}: N={N}, nnz/row {B.nnz/N:.0f}, edges >= {FLOOR}: {len(ev)} ({time.time()-t1:.0f}s)", flush=True)
    labs = {t: components(N, ei, ej, ev, t) for t in TAUS}
    for t in TAUS:
        sz = np.bincount(labs[t])
        STATS.append({"biosample": b, "tau": t, "n_windows": N, "n_clusters": len(sz), "largest_frac": float(sz.max() / N), "singleton_frac_of_windows": float((sz == 1).sum() / N),
                      "n_edges": int((ev >= t).sum())})
    ok = [t for t in TAUS if np.bincount(labs[t]).max() / N <= 0.10]
    tau_p = ok[0] if ok else TAUS[-1]
    PRIMARY[b] = {"tau": tau_p, "cap_satisfied": bool(ok)}
    lab = labs[tau_p]
    chr_split = d.split.values
    targets = {s: int((chr_split == s).sum()) for s in ("train", "val", "test")}
    new = assign_clusters(lab, targets)
    # leakage checks (all edges >= tau_p must stay within one split)
    k = ev >= tau_p
    assert (new[ei[k]] == new[ej[k]]).all(), "an edge >= tau crosses cluster splits"
    # residual cross-split similarity at the floor and max Jaccard to any TRAIN window, both splits
    def maxj_to_train(split_vec):
        tr = split_vec == "train"
        mj = np.zeros(N, dtype=np.float32)
        for a, c in ((ei, ej), (ej, ei)):
            k2 = tr[c]
            np.maximum.at(mj, a[k2], ev[k2])
        return mj
    mj_chr, mj_new = maxj_to_train(chr_split), maxj_to_train(new)
    mj_any = np.zeros(N, dtype=np.float32)
    np.maximum.at(mj_any, ei, ev)
    np.maximum.at(mj_any, ej, ev)
    for sname in ("val", "test"):
        for lab_name, mj, sv in (("chromosome", mj_chr, chr_split), ("cluster", mj_new, new)):
            sel = sv == sname
            STATS.append({"biosample": b, "tau": tau_p, "row": "cross_split", "split_scheme": lab_name, "split": sname, "n": int(sel.sum()),
                          **{f"frac_maxJ_to_train_ge_{t}": float((mj[sel] >= t).mean()) for t in TAUS}})
    y = d.label_binary.values
    print(f"[{time.time()-T0:.0f}s] {b}: primary tau {tau_p} (cap ok {bool(ok)}); clusters {len(np.bincount(lab))}; largest {np.bincount(lab).max()}; "
          f"test frac maxJ>=tau to train: chromosome {(mj_chr[chr_split=='test']>=tau_p).mean():.3f}, cluster {(mj_new[new=='test']>=tau_p).mean():.3f}; "
          f"pos rate cluster split " + ", ".join(f"{s} {y[new==s].mean():.3f}" for s in ("train", "val", "test")), flush=True)
    fr = pd.DataFrame({"id": d.id.values, "chrom": d.chrom.values, "chr_split": chr_split, "cluster_split": new, "label": y,
                       **{f"cluster_tau{t}": labs[t] for t in TAUS}, "primary_tau": tau_p,
                       "maxJ_to_train_chr": mj_chr, "maxJ_to_train_cluster": mj_new, "maxJ_any": mj_any})
    fr.to_csv(OUT / f"clusters_{b}.csv.gz", index=False)
    FRAMES[b] = (d, B)
    pd.DataFrame(STATS).to_csv(OUT / "cluster_stats.csv", index=False)
    del ei, ej, ev
    _G.clear()

# %% [markdown]
# ## Validate the similarity measure against alignment (GM12878 random sample)

# %%
def install_mappy():
    try:
        import mappy  # noqa
        return True
    except Exception:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mappy"], capture_output=True, text=True)
        print("pip install mappy:", r.returncode, r.stderr[-300:])
        try:
            import mappy  # noqa
            return True
        except Exception as e:
            print("mappy unavailable:", repr(e))
            return False


HAVE_MAPPY = install_mappy()
d, Bfull = FRAMES["gm12878"]
NV = 1500 if SMOKE else 4000
rs = np.random.default_rng(0)
sel = np.sort(rs.choice(len(d), min(NV, len(d)), replace=False))
vs = d.sequence.values[sel].tolist()
Bv = Bfull[sel].tocsr()
nv = np.asarray(Bv.sum(1)).ravel()
Ij = (Bv @ Bv.T).tocoo()
keep = Ij.col > Ij.row
pr, pc, pv = Ij.row[keep], Ij.col[keep], Ij.data[keep]
pj = pv / (nv[pr] + nv[pc] - pv)
n_any = len(pj)
kk = pj >= 0.02  # enumerate pairs from 0.02 up; the baseline bin is sampled below
pr, pc, pj = pr[kk], pc[kk], pj[kk]
print("validation sample", len(vs), "pairs with any shared 8-mer", n_any, "pairs with Jaccard >= 0.02", len(pj))

hits = {}  # (i, j) i<j -> (blen, identity) best hit
tool = []
if HAVE_MAPPY:
    import mappy
    fa = "/kaggle/working/val_sample.fa"
    with open(fa, "w") as fh:
        for i, s in enumerate(vs):
            fh.write(f">w{i}\n{s}\n")
    al = mappy.Aligner(fa, preset="map-ont", k=11, w=5, best_n=50, n_threads=NPROC)
    assert al, "mappy index failed"
    for i, s in enumerate(vs):
        for h in al.map(s):
            j = int(h.ctg[1:])
            if j == i or h.blen == 0:
                continue
            key = (min(i, j), max(i, j))
            cand = (h.blen, h.mlen / h.blen)
            if key not in hits or cand[0] > hits[key][0]:
                hits[key] = cand
    tool.append(f"minimap2 via mappy {mappy.__version__} (preset map-ont, k=11, w=5, best_n=50)")
    print(f"[{time.time()-T0:.0f}s] minimap2 pairs with any hit: {len(hits)}", flush=True)
mm_supported = {k for k, (bl, idn) in hits.items() if bl >= 100 and idn >= 0.70}

# Jaccard of every minimap2-supported pair (exact, even when below the enumeration floor)
def jac_pair(i, j):
    a, c = Bv.indices[Bv.indptr[i] : Bv.indptr[i + 1]], Bv.indices[Bv.indptr[j] : Bv.indptr[j + 1]]
    inter = len(np.intersect1d(a, c, assume_unique=True))
    return inter / (len(a) + len(c) - inter)


pair_j = {(int(a), int(c)): float(v) for a, c, v in zip(pr, pc, pj)}
mm_rows = [{"i": i, "j": j, "jaccard": (pair_j[(i, j)] if (i, j) in pair_j else jac_pair(i, j)), "blen": hits[(i, j)][0], "identity": hits[(i, j)][1]} for (i, j) in mm_supported]
pd.DataFrame(mm_rows).to_csv(OUT / "validation_minimap2_supported_pairs.csv", index=False)

# Smith-Waterman on a stratified pair sample
try:
    import Bio
    from Bio import Align
    ALN = Align.PairwiseAligner(mode="local", match_score=1, mismatch_score=-2, open_gap_score=-3, extend_gap_score=-1)
    tool.append(f"Biopython {Bio.__version__} PairwiseAligner local (match 1, mismatch -2, gap open -3, extend -1), both strands")
except Exception as e:
    ALN = None
    print("Biopython aligner unavailable", repr(e))


def revcomp(s):
    return s[::-1].translate(str.maketrans("ACGTN", "TGCAN"))


def sw_pair(a, c):
    best = None
    for q in (c, revcomp(c)):
        aln = ALN.align(a, q)[0]
        sc = aln.score
        if best is None or sc > best[0]:
            best = (sc, aln, q)
    sc, aln, q = best
    blocks = list(zip(aln.aligned[0], aln.aligned[1]))
    match = cols = 0
    for (a0, a1), (c0, c1) in blocks:
        match += sum(x == y for x, y in zip(a[a0:a1], q[c0:c1]))
        cols += a1 - a0
    for (p, r) in zip(blocks[:-1], blocks[1:]):  # gap columns between consecutive blocks
        cols += max(r[0][0] - p[0][1], r[1][0] - p[1][1])
    return sc, cols, (match / cols if cols else 0.0)


BINS = [0.0, 0.02, 0.03, 0.05, 0.10, 0.20, 1.01]
bin_names = [f"[{BINS[i]},{BINS[i+1]})" for i in range(len(BINS) - 1)]
rows = []
n_per_bin = 12 if SMOKE else 60
rsw = np.random.default_rng(1)
# baseline bin: random pairs of the sample (mostly unrelated); other bins from the enumerated pairs
n_all = len(vs)
base = [(int(a), int(c)) for a, c in zip(rsw.integers(0, n_all, 4000), rsw.integers(0, n_all, 4000)) if a < c]
base_j = np.array([(pair_j[p] if p in pair_j else jac_pair(*p)) for p in base])
for bi in range(len(BINS) - 1):
    lo, hi = BINS[bi], BINS[bi + 1]
    if lo == 0.0:
        pairs = [p for p, v in zip(base, base_j) if v < hi]
        tot = len(pairs)
    else:
        k2 = (pj >= lo) & (pj < hi)
        pairs = [(int(a), int(c)) for a, c in zip(pr[k2], pc[k2])]
        tot = len(pairs)
    sup_mm = float(np.mean([(p in mm_supported) for p in pairs])) if (pairs and HAVE_MAPPY) else np.nan
    sw_n = sw_sup = 0
    if ALN is not None and pairs:
        pick = rsw.choice(len(pairs), min(n_per_bin, len(pairs)), replace=False)
        for k in pick:
            i, j = pairs[k]
            sc, cols, idn = sw_pair(vs[i], vs[j])
            sw_n += 1
            sw_sup += int(cols >= 100 and idn >= 0.70)
    rows.append({"jaccard_bin": bin_names[bi], "n_pairs_in_bin_sample": tot, "frac_supported_minimap2": sup_mm, "n_sw_tested": sw_n,
                 "frac_supported_smith_waterman": (sw_sup / sw_n) if sw_n else np.nan})
    print(f"[{time.time()-T0:.0f}s] bin {bin_names[bi]}: pairs {tot}, minimap2-supported {sup_mm}, SW {sw_sup}/{sw_n}", flush=True)
VB = pd.DataFrame(rows)
VB.to_csv(OUT / "validation_by_jaccard_bin.csv", index=False)

# precision and recall at each tau
mj = np.array([r["jaccard"] for r in mm_rows]) if mm_rows else np.array([])
PR = []
for t in TAUS:
    sel_t = pj >= t
    n_t = int(sel_t.sum())
    prec = float(np.mean([(int(a), int(c)) in mm_supported for a, c in zip(pr[sel_t], pc[sel_t])])) if (n_t and HAVE_MAPPY) else np.nan
    rec = float((mj >= t).mean()) if len(mj) else np.nan
    PR.append({"tau": t, "n_pairs_jaccard_ge_tau": n_t, "precision_minimap2": prec, "n_minimap2_supported_pairs": len(mm_supported), "recall_minimap2": rec})
PRD = pd.DataFrame(PR)
PRD.to_csv(OUT / "validation_precision_recall.csv", index=False)
print(PRD.to_string(index=False))
tp = PRIMARY["gm12878"]["tau"]
r_ = PRD[PRD.tau == tp].iloc[0]
H2 = None if not HAVE_MAPPY else bool(r_.precision_minimap2 >= 0.5 and r_.recall_minimap2 >= 0.5)
print("H2 at GM12878 primary tau", tp, "->", H2)

json.dump({"primary": PRIMARY, "taus": TAUS, "k": K, "canonical": True, "alignment_tools": tool, "mappy_available": HAVE_MAPPY, "validation_sample": len(vs),
           "supported_definition": "aligned block >= 100 bp and identity >= 0.70", "H2_at_primary_tau_gm12878": H2, "smoke": SMOKE, "cpus": NPROC,
           "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
