"""Experiment 69: AlphaGenome invariance under context scaling (2 kb / 4 kb windows).

Precommitted design and rules: docs/research/exp69_plan.md. This script scores and reports per
biosample; the aggregate R1 verdict (full-minus-matched gap <= 0.03 at BOTH 2 kb and 4 kb in
>= 2 of 3 biosamples) is read from the three result JSONs offline.

Usage: python score.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional per-class sample cap (smoke only;
  LIMIT 100 -> 100 positives + 100 negatives per length; the full run takes 1000 + 1000)

Needs secrets HF_TOKEN and ALPHAGENOME_API_KEY. Input mounted read-only: /input/win
(PxALabs/irg-lm-windows). Output: exp69_{bio}.json (smoke: smoke_exp69_{bio}.json) ->
PxALabs/irg-cim-runs, both lengths in one JSON per biosample.

Windows: the test-split rows of {bio}_gc_matched.parquet, extended around the same centres
c0 = (start+end)//2 to 2 kb [c0-1000, c0+1000) and 4 kb [c0-2000, c0+2000), extracted from the
pinned hg38 chromFa tarball (sha256-verified download, 3 attempts) exactly as exp 61's
hf_jobs/61-longcontext/run.py (centre-extension;
per-length drop if the interval leaves the chromosome or > 5% of bases are N; the 1 kb core of
every extracted window must equal the parquet sequence, asserted at rate 1.0). PER (biosample,
length): nsample positives + nsample negatives drawn from the scored-eligible test windows with
np.random.default_rng(0), without replacement (1000 + 1000 full; LIMIT + LIMIT smoke).

Scoring: the AlphaGenome API exactly as exp 40's hf_jobs/40-alphagenome/score.py:
dna_client.create(ALPHAGENOME_API_KEY); predict_interval on the window interval resized to
SEQUENCE_LENGTH_1MB; requested_outputs=[DNASE]; the biosample's own-cell ontology term (tcell
CL:0000900, k562 EFO:0002067, gm12878 EFO:0002784); 8-attempt retry with exponential backoff;
score = mean predicted DNase over the window (the centre L/2 of the returned interval; exp 40
took the centre 1 kb). Dedupe (recorded in the plan): the 2 kb and 4 kb windows of a centre
resize to the identical 1 MB interval, so one API call per unique (chrom, c0) serves both
lengths; both means are read from the same returned track.

Metrics per (biosample, length): full AUROC on the scored sample; matched AUROC on the GC x CpG
o/e 8x8 matched subset within the sample (matched_mask mseed 0, verbatim from the templates;
GC/CpG computed from the extracted sequences at that length); gap = full - matched.
"""
import hashlib, json, os, subprocess, sys, tarfile, time, urllib.request

for _att in range(3):  # transient PyPI read timeouts happen on the cluster
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "alphagenome", "huggingface_hub", "pandas", "numpy", "pyarrow", "scipy"], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
    if r.returncode == 0: break
assert r.returncode == 0
import numpy as np, pandas as pd
from huggingface_hub import HfApi
from alphagenome.models import dna_client
from alphagenome.data import genome
from scipy.stats import rankdata

tokn = os.environ["HF_TOKEN"]
api = HfApi(token=tokn)
RUNS_REPO = "PxALabs/irg-cim-runs"
TERMS = {"tcell": "CL:0000900", "k562": "EFO:0002067", "gm12878": "EFO:0002784"}
URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chromFa.tar.gz"
SHA = "2260cc9513b5194156fe7066bf9bac7d2ee598ab391b0651ad511bfe9d720a11"
NSAMPLE = 1000  # per class per (biosample, length) in the full run

bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
ntake = LIMIT if SMOKE else NSAMPLE
PFX = "smoke_" if SMOKE else ""
OUTFILE = f"{PFX}exp69_{bio}.json"
term = TERMS[bio]


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


# ---------- benchmark helpers (verbatim from the templates / hf_jobs/63-hybrid/train.py) ----------
LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i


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


def gc_of(s):  # (C + G) / L, the stats_from_codes formula (N counts in L), on the extracted string
    return (s.count("C") + s.count("G")) / len(s)


# ---------- data: the test-split windows (the same windows as exp 40 / exp 61) ----------
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
dt = d[d.split.values == "test"].reset_index(drop=True)
Y = dt.label_binary.values.astype(np.int64)
C0 = ((dt.start.values.astype(np.int64)) + (dt.end.values.astype(np.int64))) // 2
CHROMS = dt.chrom.astype(str).values
IDS = dt.id.values
XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in dt.sequence])  # 1 kb cores
N = len(dt)
print(bio, "test rows", N, "pos", int(Y.sum()), "term", term, flush=True)


# ---------- genome download (pinned URL + sha256, as exp 61) ----------
dl = {"url": URL}
t0 = time.time()
path = "/tmp/hg38.chromFa.tar.gz"
sha_ok = False
for att in range(3):
    try:
        urllib.request.urlretrieve(URL, path)
    except Exception as e:
        print("download attempt", att, "failed:", e, flush=True)
    else:
        dl["bytes"] = int(os.path.getsize(path))
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""): h.update(chunk)
        dl["sha256"] = h.hexdigest()
        print("downloaded", dl["bytes"], "bytes, sha256", dl["sha256"], "attempt", att, flush=True)
        if dl["sha256"] == SHA:
            sha_ok = True
            break
        print("sha256 mismatch on attempt", att, "- retrying download", flush=True)
    if att < 2:
        time.sleep(10)
dl["seconds"] = round(time.time() - t0, 1)
assert sha_ok, f"genome sha256 mismatch after 3 attempts: got {dl.get('sha256')} ({dl.get('bytes')} bytes)"
print("download ok:", dl["bytes"], "bytes in", dl["seconds"], "s", flush=True)

# ---------- extract 2 kb / 4 kb around the same centres (exp 61 protocol) ----------
need = sorted(set(CHROMS.tolist()))
S2, S4 = [None] * N, [None] * N
ok2 = np.zeros(N, dtype=bool); ok4 = np.zeros(N, dtype=bool)
t0 = time.time(); found = {}
with tarfile.open(path, "r:gz") as tf:
    for member in tf:
        base = os.path.basename(member.name)
        chrom = base[:-3] if base.endswith(".fa") else base
        if not member.isfile() or chrom not in need or chrom in found: continue
        fh = tf.extractfile(member)
        seq = "".join(fh.read().decode("ascii", "ignore").split("\n")[1:]).upper()
        found[chrom] = len(seq)
        for i in np.where(CHROMS == chrom)[0]:
            c0 = C0[i]
            a, b = c0 - 1000, c0 + 1000
            if 0 <= a and b <= len(seq):
                s2 = seq[a:b]
                if s2.count("N") <= 100:  # <= 5% of 2000
                    S2[i] = s2; ok2[i] = True
            a, b = c0 - 2000, c0 + 2000
            if 0 <= a and b <= len(seq):
                s4 = seq[a:b]
                if s4.count("N") <= 200:  # <= 5% of 4000
                    S4[i] = s4; ok4[i] = True
        del seq
        print(f"extracted {chrom} ({found[chrom]} bp, {time.time()-t0:.0f}s)", flush=True)
assert set(need) <= set(found), f"missing chromosomes in tarball: {set(need) - set(found)}"
dl["chroms"] = sorted(found)
os.remove(path)


def mid_match(S, ok, off):  # 1 kb core of every extracted window vs the parquet sequence
    idx = np.where(ok)[0]; mism = 0
    for i in idx:
        if np.any(LUT[np.frombuffer(S[i][off:off + 1000].encode(), dtype=np.uint8)] != XI[i]):
            mism += 1
    return 1.0 - mism / max(len(idx), 1), int(mism)


mr2, mism2 = mid_match(S2, ok2, 500)
mr4, mism4 = mid_match(S4, ok4, 1500)
print(f"mid-match: 2kb {mr2:.4f} mism {mism2} ({ok2.sum()} ok), 4kb {mr4:.4f} mism {mism4} ({ok4.sum()} ok)", flush=True)
assert mr2 == 1.0 and mr4 == 1.0, "genome/parquet 1kb-core mismatch - wrong build?"


# ---------- per (biosample, length) subsample from the scored-eligible test windows ----------
def subsample(ok):
    rng = np.random.default_rng(0)  # fixed per (biosample, length), per the plan
    pos = np.where(ok & (Y == 1))[0]; neg = np.where(ok & (Y == 0))[0]
    npos = min(ntake, len(pos)); nneg = min(ntake, len(neg))
    assert npos > 0 and nneg > 0, "empty eligible class"
    sp = np.sort(rng.choice(pos, npos, replace=False))
    sn = np.sort(rng.choice(neg, nneg, replace=False))
    return np.concatenate([sp, sn]), int(len(pos)), int(len(neg))


samples = {}
for Lname, ok in (("2000", ok2), ("4000", ok4)):
    idx_s, nel_pos, nel_neg = subsample(ok)
    samples[Lname] = {"idx": idx_s, "n_eligible_pos": nel_pos, "n_eligible_neg": nel_neg}
    print(Lname, "sample", len(idx_s), "of eligible", nel_pos, "pos /", nel_neg, "neg", flush=True)

# ---------- AlphaGenome API (exactly as exp 40 score.py), one call per unique centre ----------
dna_model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])
keys = sorted({(CHROMS[i], int(C0[i])) for s in samples.values() for i in s["idx"]},
              key=lambda k: (k[0], k[1]))
key_half = {}
for Lname, s in samples.items():
    half = int(Lname) // 2
    for i in s["idx"]:
        k = (CHROMS[i], int(C0[i]))
        key_half[k] = max(key_half.get(k, 0), half)
print("unique centres to score:", len(keys), flush=True)


def score_interval(chrom, c0, half):
    iv = genome.Interval(chromosome=chrom, start=c0 - half, end=c0 + half).resize(dna_client.SEQUENCE_LENGTH_1MB)
    for attempt in range(8):
        try:
            out = dna_model.predict_interval(interval=iv, requested_outputs=[dna_client.OutputType.DNASE], ontology_terms=[term])
            dn = out.dnase
            vals = dn.values  # (L, n_tracks)
            if vals.shape[1] == 0:
                raise ValueError("no DNASE track returned for term " + term)
            names = dn.metadata["name"].astype(str).tolist() if "name" in dn.metadata else [term] * vals.shape[1]
            ti = names.index(term) if term in names else 0
            c = (dn.interval.start + dn.interval.end) // 2
            means = {}
            for h in (1000, 2000):  # the 2 kb and 4 kb means from the same returned track
                lo, hi = c - h, c + h
                lo_off = max(lo - dn.interval.start, 0)
                hi_off = min(hi - dn.interval.start, vals.shape[0])
                w = vals[lo_off:hi_off, ti]
                if w.size == 0:
                    raise ValueError(f"empty DNASE slice at half {h} (returned {vals.shape[0]} rows)")
                means[2 * h] = float(np.mean(w))
            return means[2000], means[4000], int(vals.shape[1]), len(names), attempt
        except Exception as e:
            if attempt == 7:
                raise
            wait = min(2 ** attempt * 5, 300)
            print(f"  retry {attempt} after {wait}s: {repr(e)[:120]}", flush=True)
            time.sleep(wait)


t0, done, nretry = time.time(), 0, 0
scored = {}  # (chrom, c0) -> {"2000": mean, "4000": mean}
for chrom, c0 in keys:
    m2, m4, ntracks, nnames, att = score_interval(chrom, c0, key_half[(chrom, c0)])
    nretry += att
    scored[(chrom, c0)] = {"2000": m2, "4000": m4}
    done += 1
    if done % 50 == 0:
        el = time.time() - t0
        print(f"{done}/{len(keys)} last2k={m2:.4f} rate={done/el*3600:.0f}/h eta={el/done*(len(keys)-done)/60:.0f}min", flush=True)
    if done % 500 == 0:  # periodic local checkpoint (as exp 40)
        jdump({f"{k[0]}:{k[1]}": v for k, v in scored.items()}, "/tmp/exp69_partial.json")
api_sec = time.time() - t0
print(f"scored {done} centres in {api_sec/60:.1f} min ({nretry} retry attempts, {ntracks} tracks, {nnames} names)", flush=True)

# ---------- metrics per (biosample, length) ----------
res_lengths = {}
for Lname, ok, S in (("2000", ok2, S2), ("4000", ok4, S4)):
    s = samples[Lname]
    idx_s = s["idx"]
    ids = [str(IDS[i]) for i in idx_s]
    y = Y[idx_s]
    scores = np.array([scored[(CHROMS[i], int(C0[i]))][Lname] for i in idx_s], dtype=np.float64)
    assert np.isfinite(scores).all(), "non-finite API score"
    seqs_s = [S[i] for i in idx_s]
    gc = np.array([gc_of(x) for x in seqs_s], dtype=np.float32)
    oe = cpg_oe(seqs_s)
    full = fast_auc(y, scores)
    MK = matched_mask(gc, oe, y)
    assert MK.sum() > 0 and 0 < y[MK].sum() < MK.sum(), "degenerate matched subset"
    matched = fast_auc(y[MK], scores[MK])
    nb = 8  # per-cell counts on the same grid as matched_mask (digitize is rng-free)
    gb = np.digitize(gc, np.quantile(gc, np.linspace(0, 1, nb + 1)[1:-1]))
    ob = np.digitize(oe, np.quantile(oe, np.linspace(0, 1, nb + 1)[1:-1]))
    n_per_cell = []
    for g in range(nb):
        row = []
        for o in range(nb):
            cell = (gb == g) & (ob == o)
            pi = int((cell & (y == 1)).sum()); ni = int((cell & (y == 0)).sum())
            row.append(2 * min(pi, ni))
        n_per_cell.append(row)
    assert sum(sum(r) for r in n_per_cell) == int(MK.sum()), "per-cell counts disagree with matched_mask"
    res_lengths[Lname] = {
        "n_eligible_pos": s["n_eligible_pos"], "n_eligible_neg": s["n_eligible_neg"],
        "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()),
        "window_ids": ids, "labels": [int(v) for v in y], "scores": [round(float(v), 6) for v in scores],
        "full_auc": full, "matched_auc": matched, "gap": full - matched,
        "n_matched": int(MK.sum()), "n_per_cell": n_per_cell,
    }
    print(f"{Lname}: full {full:.4f} matched {matched:.4f} gap {full - matched:.4f} (matched n {MK.sum()})", flush=True)

out = {
    "experiment": 69, "biosample": bio, "smoke": SMOKE, "term": term,
    "n_take_per_class": int(ntake),
    "genome_download": dl,
    "extraction": {"n_test": int(N), "n_pos_test": int(Y.sum()),
                   "ok_2000": int(ok2.sum()), "ok_4000": int(ok4.sum()),
                   "dropped_edge_or_n_2000": int(N - ok2.sum()), "dropped_edge_or_n_4000": int(N - ok4.sum()),
                   "mid_match_rate_2000": mr2, "mid_match_mismatch_2000": mism2,
                   "mid_match_rate_4000": mr4, "mid_match_mismatch_4000": mism4},
    "api": {"unique_centres": len(keys), "calls": done, "retry_attempts": int(nretry),
            "seconds": round(api_sec, 1)},
    "lengths": res_lengths,
    "exp40_reference": {"note": "1 kb gaps 0.024/0.015/0.007 (exp 40 record); the 1 kb leg of the "
                                "R2 trajectory is read from exp 40, not recomputed here."},
}
jdump(out, OUTFILE)
api.upload_file(path_or_fileobj=OUTFILE, path_in_repo=OUTFILE, repo_id=RUNS_REPO, repo_type="dataset",
                commit_message=f"exp69 {PFX}{bio} context-scaling scores")
print("uploaded", OUTFILE, flush=True)
print("DONE", flush=True)
