# %% [markdown]
# # 26a - Validate 8-mer Jaccard against alignment, then build the cluster-disjoint split (CPU; part of experiment W3.3, notebook 26)
#
# Companion to notebook 26 (hypotheses H1/H0/H2 and the decision rule are in its header; the amendment below is also recorded there).
#
# AMENDMENT (written after the 26a smoke run, before any full run; the smoke run showed that random 1 kb windows already have canonical-8-mer Jaccard of ~0.02-0.03,
# so the original grid {0.03..0.20} sat inside the compositional background and the first full attempt ran out of memory on tau = 0.03 edges):
#  * tau grid is {0.10, 0.15, 0.20, 0.30, 0.50}. ONE common tau for the three biosamples = the lowest grid value such that (i) the largest component holds <= 10% of
#    the windows in every biosample and (ii) precision against alignment (below) is >= 0.5. If no value qualifies, 0.50 is used and flagged ("not validated").
#  * Alignment tools: BLAST+ blastn (installed with apt-get from inside Kaggle; primary), minimap2 via mappy (secondary; note minimap2 drops highly repetitive minimizers, so it
#    under-reports repeat-family homology) and Biopython Smith-Waterman on a stratified pair sample. The tools actually available are recorded in protocol.json.
#    Alignment-supported pair = any local alignment >= 100 bp at >= 70% identity (BLAST e-value <= 1e-5).
#  * Precision(tau) = fraction of sampled pairs with Jaccard >= tau that are BLAST-supported; recall(tau) = fraction of BLAST-supported pairs with Jaccard >= tau.
#    H2 (usable homology proxy): precision >= 0.5 AND recall >= 0.5 at the common tau.
#
# Other design points unchanged: Jaccard of canonical 8-mer sets of 1 kb windows, exact all pairs per biosample; clusters = connected components at Jaccard >= tau;
# whole clusters go to one split (largest first, to the split with the largest remaining deficit vs the chromosome-split sizes); asserted no edge >= tau crosses splits.
# CPU only; internet on only to install packages (no data is sent anywhere).

# %%
import glob, json, os, shutil, subprocess, sys, time, warnings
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
TAUS = [0.10, 0.15, 0.20, 0.30, 0.50]
FLOOR = min(TAUS)
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
m = glob.glob("/kaggle/input/**/tcell_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
NPROC = os.cpu_count() or 2
print("smoke", SMOKE, "cpus", NPROC, "data", DATA)


def load(b):
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet")
    if SMOKE:
        d = d.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 1500), random_state=0))
    return d.reset_index(drop=True)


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
_u, CANON_IDX = np.unique(CANON, return_inverse=True)  # compact ids
NFEAT = len(_u)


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


_s = "ACGTTGCAAGGCTTAACCGGATATCGCGAT" * 3
_rc = _s[::-1].translate(str.maketrans("ACGT", "TGCA"))
assert np.array_equal(kmer_set_ids(_s), kmer_set_ids(_rc)), "canonical k-mer sets differ between a sequence and its reverse complement"
print("canonical 8-mers", NFEAT, "; canonical-set test passed")

# %% [markdown]
# ## Install alignment tools

# %%
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-400:]


TOOLS = []
HAVE_BLAST = shutil.which("blastn") is not None
if not HAVE_BLAST:
    print("apt-get:", sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ncbi-blast+")[0])
    HAVE_BLAST = shutil.which("blastn") is not None
if HAVE_BLAST:
    TOOLS.append(sh("blastn -version")[1].strip().split("\n")[0] + " (blastn, task blastn, e-value 1e-5, default DUST)")
print("blastn:", HAVE_BLAST, TOOLS)
try:
    import mappy
except Exception:
    print("pip mappy:", sh(f"{sys.executable} -m pip install -q mappy")[0])
    try:
        import mappy
    except Exception as e:
        mappy = None
        print("mappy unavailable", repr(e))
if mappy is not None:
    TOOLS.append(f"minimap2 via mappy {mappy.__version__} (map-ont, k=11, w=5, best_n=50)")
try:
    from Bio import Align
    import Bio
except Exception:
    print("pip biopython:", sh(f"{sys.executable} -m pip install -q biopython")[0])
    try:
        from Bio import Align
        import Bio
    except Exception as e:
        Align = None
        print("biopython unavailable", repr(e))
if Align is not None:
    ALN = Align.PairwiseAligner(mode="local", match_score=1, mismatch_score=-2, open_gap_score=-3, extend_gap_score=-1)
    TOOLS.append(f"Biopython {Bio.__version__} PairwiseAligner local (match 1, mismatch -2, gap open -3, extend -1), both strands")
print(TOOLS)

# %% [markdown]
# ## Validation on a random GM12878 sample: Jaccard vs alignment

# %%
dv = load("gm12878")
chars = pd.Series(list("".join(dv.sequence.values[:200]))).value_counts()
print("character counts in 200 windows:", chars.to_dict())
NV = 1500 if SMOKE else 4000
rs = np.random.default_rng(0)
sel = np.sort(rs.choice(len(dv), min(NV, len(dv)), replace=False))
vs = dv.sequence.values[sel].tolist()
Bv = binary_csr(vs)
nv = np.asarray(Bv.sum(1)).ravel()
Ij = (Bv @ Bv.T).tocoo()
keep = Ij.col > Ij.row
pr, pc, pv = Ij.row[keep], Ij.col[keep], Ij.data[keep]
pj = pv / (nv[pr] + nv[pc] - pv)
bg = pj.copy()
print("random-pair Jaccard quantiles (5,25,50,75,95,99,99.9):", np.round(np.percentile(bg, [5, 25, 50, 75, 95, 99, 99.9]), 4).tolist())
pd.DataFrame({"q": [5, 25, 50, 75, 95, 99, 99.9], "jaccard": np.percentile(bg, [5, 25, 50, 75, 95, 99, 99.9])}).to_csv(OUT / "background_jaccard_quantiles.csv", index=False)
kk = pj >= 0.05
pr, pc, pj = pr[kk], pc[kk], pj[kk]
pair_j = {(int(a), int(c)): float(v) for a, c, v in zip(pr, pc, pj)}
print("validation sample", len(vs), "pairs enumerated with Jaccard >= 0.05:", len(pj))


def jac_pair(i, j):
    a, c = Bv.indices[Bv.indptr[i] : Bv.indptr[i + 1]], Bv.indices[Bv.indptr[j] : Bv.indptr[j + 1]]
    inter = len(np.intersect1d(a, c, assume_unique=True))
    return inter / (len(a) + len(c) - inter)


def pj_of(p):
    return pair_j[p] if p in pair_j else jac_pair(*p)


fa = "/kaggle/working/val_sample.fa"
with open(fa, "w") as fh:
    for i, s in enumerate(vs):
        fh.write(f">w{i}\n{s}\n")

blast_sup = set()
if HAVE_BLAST:
    t1 = time.time()
    print(sh(f"makeblastdb -in {fa} -dbtype nucl -out /kaggle/working/valdb")[0])
    r = subprocess.run(f"blastn -task blastn -query {fa} -db /kaggle/working/valdb -evalue 1e-5 -max_target_seqs 5000 -num_threads {NPROC} "
                       f"-outfmt '6 qseqid sseqid pident length evalue' -out /kaggle/working/val_blast.tsv", shell=True, capture_output=True, text=True)
    print("blastn rc", r.returncode, r.stderr[-200:], f"({time.time()-t1:.0f}s)")
    bl = pd.read_csv("/kaggle/working/val_blast.tsv", sep="\t", names=["q", "s", "pident", "length", "evalue"])
    bl = bl[(bl.q != bl.s) & (bl.length >= 100) & (bl.pident >= 70)]
    for q, s_ in zip(bl.q.str[1:].astype(int), bl.s.str[1:].astype(int)):
        blast_sup.add((min(q, s_), max(q, s_)))
    print("BLAST-supported pairs:", len(blast_sup), flush=True)

mm_sup = set()
if mappy is not None:
    al = mappy.Aligner(fa, preset="map-ont", k=11, w=5, best_n=50, n_threads=NPROC)
    assert al, "mappy index failed"
    for i, s in enumerate(vs):
        for h in al.map(s):
            j = int(h.ctg[1:])
            if j != i and h.blen >= 100 and h.mlen / h.blen >= 0.70:
                mm_sup.add((min(i, j), max(i, j)))
    print("minimap2-supported pairs:", len(mm_sup), flush=True)


def revcomp(s):
    return s[::-1].translate(str.maketrans("ACGTN", "TGCAN"))


def sw_pair(a, c):
    best = None
    for q in (c, revcomp(c)):
        aln = ALN.align(a, q)[0]
        if best is None or aln.score > best[0]:
            best = (aln.score, aln, q)
    sc, aln, q = best
    blocks = list(zip(aln.aligned[0], aln.aligned[1]))
    match = cols = 0
    for (a0, a1), (c0, c1) in blocks:
        match += sum(x == y for x, y in zip(a[a0:a1], q[c0:c1]))
        cols += a1 - a0
    for p, r_ in zip(blocks[:-1], blocks[1:]):
        cols += max(r_[0][0] - p[0][1], r_[1][0] - p[1][1])
    return cols, (match / cols if cols else 0.0)


BINS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.01]
bin_names = [f"[{BINS[i]},{BINS[i+1]})" for i in range(len(BINS) - 1)]
n_per_bin = 12 if SMOKE else 60
rsw = np.random.default_rng(1)
n_all = len(vs)
base = [(int(a), int(c)) for a, c in zip(rsw.integers(0, n_all, 3000), rsw.integers(0, n_all, 3000)) if a < c]
base = [p for p in base if pj_of(p) < 0.05]
rows = []
for bi in range(len(BINS) - 1):
    lo, hi = BINS[bi], BINS[bi + 1]
    if lo == 0.0:
        pairs = base
    else:
        k2 = (pj >= lo) & (pj < hi)
        pairs = [(int(a), int(c)) for a, c in zip(pr[k2], pc[k2])]
    f_b = float(np.mean([p in blast_sup for p in pairs])) if (pairs and HAVE_BLAST) else np.nan
    f_m = float(np.mean([p in mm_sup for p in pairs])) if (pairs and mappy is not None) else np.nan
    sw_n = sw_sup = 0
    if Align is not None and pairs:
        for k in rsw.choice(len(pairs), min(n_per_bin, len(pairs)), replace=False):
            cols, idn = sw_pair(vs[pairs[k][0]], vs[pairs[k][1]])
            sw_n += 1
            sw_sup += int(cols >= 100 and idn >= 0.70)
    rows.append({"jaccard_bin": bin_names[bi], "n_pairs": len(pairs), "frac_supported_blast": f_b, "frac_supported_minimap2": f_m, "n_sw_tested": sw_n,
                 "frac_supported_smith_waterman": (sw_sup / sw_n) if sw_n else np.nan})
    print(f"[{time.time()-T0:.0f}s] bin {bin_names[bi]}: pairs {len(pairs)}, BLAST {f_b}, minimap2 {f_m}, SW {sw_sup}/{sw_n}", flush=True)
pd.DataFrame(rows).to_csv(OUT / "validation_by_jaccard_bin.csv", index=False)

ref = blast_sup if HAVE_BLAST else mm_sup
mj = np.array([pj_of(p) for p in ref]) if ref else np.array([])
pd.DataFrame([{"i": p[0], "j": p[1], "jaccard": pj_of(p)} for p in ref]).to_csv(OUT / "validation_alignment_supported_pairs.csv", index=False)
PRREC = []
for t in TAUS:
    s_t = pj >= t
    prec = float(np.mean([(int(a), int(c)) in ref for a, c in zip(pr[s_t], pc[s_t])])) if (s_t.sum() and ref is not None) else np.nan
    PRREC.append({"tau": t, "reference_tool": "blast" if HAVE_BLAST else "minimap2", "n_pairs_jaccard_ge_tau": int(s_t.sum()), "precision": prec, "n_alignment_supported_pairs": len(ref),
                  "recall": float((mj >= t).mean()) if len(mj) else np.nan})
PRD = pd.DataFrame(PRREC)
PRD.to_csv(OUT / "validation_precision_recall.csv", index=False)
print(PRD.to_string(index=False))
PREC_OK = [t for t, p in zip(PRD.tau, PRD.precision) if p == p and p >= 0.5]

# %% [markdown]
# ## Exact all-pairs Jaccard, clusters, cluster-disjoint split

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


def all_edges(B, chunk=200):
    n = np.asarray(B.sum(1)).ravel().astype(np.float32)
    _G.update(B=B, BT=B.T.tocsr(), n=n)
    jobs = [(i, min(i + chunk, B.shape[0])) for i in range(0, B.shape[0], chunk)]
    res, ne = [], 0
    if B.shape[0] < 3000 or NPROC < 2:
        it, pool = map(_chunk, jobs), None
    else:
        pool = mp.get_context("fork").Pool(NPROC)
        it = pool.imap(_chunk, jobs, chunksize=1)
    for k, r in enumerate(it):
        res.append(r)
        ne += len(r[2])
        if k % 25 == 0:
            print(f"[{time.time()-T0:.0f}s] chunk {k+1}/{len(jobs)}, edges so far {ne}", flush=True)
    if pool is not None:
        pool.close()
    _G.clear()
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
    remaining = dict(targets)
    out = np.empty(len(sizes), dtype=object)
    for c in order:
        s = max(remaining, key=lambda x: remaining[x])
        out[c] = s
        remaining[s] -= sizes[c]
    return out[lab]


STATS, DATAF, EDGES, LABS = [], {}, {}, {}
for b in BIOS:
    d = load(b)
    N = len(d)
    t1 = time.time()
    B = binary_csr(d.sequence.tolist())
    EDGES[b] = all_edges(B)
    ei, ej, ev = EDGES[b]
    print(f"[{time.time()-T0:.0f}s] {b}: N={N}, nnz/row {B.nnz/N:.0f}, edges >= {FLOOR}: {len(ev)} ({time.time()-t1:.0f}s)", flush=True)
    LABS[b] = {t: components(N, ei, ej, ev, t) for t in TAUS}
    for t in TAUS:
        sz = np.bincount(LABS[b][t])
        STATS.append({"biosample": b, "tau": t, "n_windows": N, "n_clusters": len(sz), "largest_frac": float(sz.max() / N), "singleton_frac_of_windows": float((sz == 1).sum() / N),
                      "n_edges": int((ev >= t).sum())})
    DATAF[b] = d
    del B

CAP_OK = [t for t in TAUS if all(np.bincount(LABS[b][t]).max() / len(DATAF[b]) <= 0.10 for b in BIOS)]
good = [t for t in TAUS if t in CAP_OK and t in PREC_OK]
TAU_P = good[0] if good else TAUS[-1]
PRIM = {"tau": TAU_P, "cap_ok_values": CAP_OK, "precision_ok_values": PREC_OK, "rule_satisfied": bool(good)}
print("primary tau", PRIM, flush=True)
for b in BIOS:
    d, (ei, ej, ev), lab = DATAF[b], EDGES[b], LABS[b][TAU_P]
    N = len(d)
    chr_split = d.split.values
    new = assign_clusters(lab, {s: int((chr_split == s).sum()) for s in ("train", "val", "test")})
    k = ev >= TAU_P
    assert (new[ei[k]] == new[ej[k]]).all(), "an edge >= tau crosses cluster splits"

    def maxj_to_train(split_vec):
        tr = split_vec == "train"
        mj_ = np.zeros(N, dtype=np.float32)
        for a, c in ((ei, ej), (ej, ei)):
            k2 = tr[c]
            np.maximum.at(mj_, a[k2], ev[k2])
        return mj_

    mj_chr, mj_new = maxj_to_train(chr_split), maxj_to_train(new)
    mj_any = np.zeros(N, dtype=np.float32)
    np.maximum.at(mj_any, ei, ev)
    np.maximum.at(mj_any, ej, ev)
    for sname in ("val", "test"):
        for nm, mj_, sv in (("chromosome", mj_chr, chr_split), ("cluster", mj_new, new)):
            s_ = sv == sname
            STATS.append({"biosample": b, "tau": TAU_P, "row": "cross_split", "split_scheme": nm, "split": sname, "n": int(s_.sum()),
                          **{f"frac_maxJ_to_train_ge_{t}": float((mj_[s_] >= t).mean()) for t in TAUS}})
    y = d.label_binary.values
    print(f"[{time.time()-T0:.0f}s] {b}: clusters {len(np.bincount(lab))}; largest {np.bincount(lab).max()}; test frac maxJ>=tau to train: chromosome {(mj_chr[chr_split=='test']>=TAU_P).mean():.3f}, "
          f"cluster {(mj_new[new=='test']>=TAU_P).mean():.3f}; pos rate " + ", ".join(f"{s} {y[new==s].mean():.3f}" for s in ("train", "val", "test")), flush=True)
    pd.DataFrame({"id": d.id.values, "chrom": d.chrom.values, "chr_split": chr_split, "cluster_split": new, "label": y, **{f"cluster_tau{t:g}": LABS[b][t] for t in TAUS},
                  "primary_tau": TAU_P, "maxJ_to_train_chr": mj_chr, "maxJ_to_train_cluster": mj_new, "maxJ_any": mj_any}).to_csv(OUT / f"clusters_{b}.csv.gz", index=False)
pd.DataFrame(STATS).to_csv(OUT / "cluster_stats.csv", index=False)

r_ = PRD[PRD.tau == TAU_P].iloc[0]
H2 = bool(r_.precision >= 0.5 and r_.recall >= 0.5) if (r_.precision == r_.precision and r_.recall == r_.recall) else None
print("H2 at common tau", TAU_P, ": precision", r_.precision, "recall", r_.recall, "->", H2)
json.dump({"primary": PRIM, "taus": TAUS, "k": K, "canonical": True, "alignment_tools": TOOLS, "validation_sample": len(vs), "reference_tool": "blast" if HAVE_BLAST else "minimap2",
           "supported_definition": "local alignment >= 100 bp at >= 70% identity (BLAST e-value <= 1e-5)", "H2_at_primary_tau_gm12878": H2, "smoke": SMOKE, "cpus": NPROC,
           "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
