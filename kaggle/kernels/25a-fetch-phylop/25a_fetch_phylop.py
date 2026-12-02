# %% [markdown]
# # 25a - remote phyloP queries for the 1 kb windows (CPU only; internet on; nothing large is downloaded)
#
# Queries UCSC bigWig files with pyBigWig over HTTP range requests (the files are 8-10 GB; only the blocks that overlap each window are transferred):
#   phyloP100way (hg38 goldenPath/phyloP100way), phyloP30way, Zoonomia 241-way mammals (goldenPath/hg38/cactus241way/cactus241way.phyloP.bw).
# Verified before writing this notebook with `curl -r 0-15` (HTTP 206, Content-Range total 9,870,053,206 / 8,400,229,101 / 9,644,660,543 bytes, bigWig magic 0x888FFC26).
# Windows: all validation and test windows of the three GC-matched tables (chr15-22) plus a seeded random subsample of NTR training windows per biosample.
# 100-way is fetched for every selected window (per-window summaries; per-base values for test windows); 30-way and 241-way only for test windows.
# The sign of phyloP is kept; NaN (no alignment) is kept as NaN and counted. CpG status is read from the window's own reference sequence (C of a CG and the G of a CG).
# Output: a small table (windows_phylop100.parquet, per-window summaries and a 60-bin histogram of non-CpG values) and per-base float16 arrays for test windows.
# No label is used here. Conservation is not a label anywhere in this project.

# %%
import hashlib, json, os, subprocess, sys, time, glob
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# The manylinux wheel for Python 3.13 is built WITHOUT libcurl (pyBigWig.remote == 0, remote open fails: seen in Kaggle v1/v2 of this kernel),
# so build from source against the system libcurl headers.
subprocess.run("apt-get install -y -q libcurl4-openssl-dev > /dev/null 2>&1", shell=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-binary", "pyBigWig", "--force-reinstall", "--no-cache-dir", "pyBigWig"], check=True)
import pyBigWig  # noqa: E402

assert pyBigWig.remote == 1, "pyBigWig built without remote (libcurl) support"

T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
NTR = 400 if SMOKE else 30000
SMOKE_TEST_CAP = 300  # per biosample, smoke only
NPROC = 16  # I/O bound (HTTP latency), more processes than cores
CHUNK = 100
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38"
TRACKS = {
    "p100": f"{BASE}/phyloP100way/hg38.phyloP100way.bw",
    "p30": f"{BASE}/phyloP30way/hg38.phyloP30way.bw",
    "p241": f"{BASE}/cactus241way/cactus241way.phyloP.bw",
}
EDGES = np.arange(-20.0, 10.5, 0.5)  # 60 bins of width 0.5 on [-20, 10]
NB = len(EDGES) - 1
print("cpus", NPROC, "smoke", SMOKE, flush=True)

# %% [markdown]
# ## Verify the three remote files again from inside Kaggle (range request + header + chromosomes)

# %%
import requests

def open_bw(u):
    """pyBigWig remote open with retries; falls back from https to http (public reference tracks) because libcurl TLS may fail inside Kaggle."""
    err = None
    for url in (u, u.replace("https://", "http://")):
        for a in range(3):
            try:
                h = pyBigWig.open(url)
                if h is not None:
                    return h
            except Exception as e:  # noqa: BLE001
                err = repr(e)
                print("open failed", url[:8], a, err, flush=True)
            time.sleep(2 * (a + 1))
    raise RuntimeError(f"cannot open {u}: {err}")


INFO = {}
for t, u in TRACKS.items():
    r = requests.get(u, headers={"Range": "bytes=0-15"}, timeout=60)
    assert r.status_code == 206, (t, r.status_code)
    assert r.content[:4] == bytes.fromhex("26fc8f88"), (t, r.content[:4])
    bw = open_bw(u)
    ch = bw.chroms()
    assert "chr1" in ch and "chr22" in ch, (t, list(ch)[:5])
    INFO[t] = {"url": u, "content_range": r.headers.get("Content-Range"), "last_modified": requests.head(u, timeout=60).headers.get("Last-Modified"),
               "bigwig_type_is_bigwig": bool(bw.isBigWig()), "chr1_len": int(ch["chr1"])}
    print(t, INFO[t], flush=True)
    bw.close()

# %% [markdown]
# ## Select the windows

# %%
m = glob.glob("/kaggle/input/**/tcell_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
rows = []
for b in ["tcell", "k562", "gm12878"]:
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet", columns=["id", "chrom", "start", "end", "split", "sequence"])
    d["biosample"] = b
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D["chrom"] = D.chrom.astype(str).map(lambda c: c if c.startswith("chr") else "chr" + c)
assert D.chrom.isin(list(pd.Series(["chr%d" % i for i in range(1, 23)] + ["chrX", "chrY"]))).all(), D.chrom.unique()
assert (D.end - D.start == 1000).all() and (D.sequence.str.len() == 1000).all()
D["key"] = D.chrom + ":" + D.start.astype(str) + "-" + D.end.astype(str)
print("rows", len(D), "unique windows", D.key.nunique(), D.groupby(["biosample", "split"]).size().unstack().to_dict("index"), flush=True)
sel = []
for b in ["tcell", "k562", "gm12878"]:
    d = D[D.biosample == b]
    te_va = d[d.split.isin(["val", "test"])]
    if SMOKE:
        te_va = te_va.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), SMOKE_TEST_CAP), random_state=0))
    tr = d[d.split == "train"].sample(min(NTR, int((d.split == "train").sum())), random_state=0)
    sel.append(te_va)
    sel.append(tr)
S = pd.concat(sel).drop_duplicates("key").reset_index(drop=True)
S["is_test"] = S.split.eq("test")
# a window that is test in one biosample and train in another cannot happen (split is by chromosome), but assert it
assert (D.groupby("chrom").split.nunique() == 1).all()
S = S.sort_values(["chrom", "start"]).reset_index(drop=True)
print("selected windows", len(S), "of which test", int(S.is_test.sum()), flush=True)

# %% [markdown]
# ## Remote queries (multiprocessing; each process keeps its own handle; sorted by position so HTTP block reads are reused)

# %%
HANDLES = {}


def _handle(track):
    if track not in HANDLES:
        HANDLES[track] = open_bw(TRACKS[track])
    return HANDLES[track]


def cpg_mask(seq):
    a = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
    cg = (a[:-1] == ord("C")) & (a[1:] == ord("G"))
    m = np.zeros(len(a), dtype=bool)
    m[:-1] |= cg
    m[1:] |= cg
    return m


def summarise(v, cpg):
    valid = ~np.isnan(v)
    nc = valid & ~cpg
    x = v[nc]
    out = {"n_valid": int(valid.sum()), "na_frac": float(1 - valid.mean()), "n_cpg": int((valid & cpg).sum())}
    out["mean_all"] = float(v[valid].mean()) if valid.any() else np.nan
    out["mean_cpg"] = float(v[valid & cpg].mean()) if (valid & cpg).any() else np.nan
    if len(x):
        out.update(mean_noncpg=float(x.mean()), med_noncpg=float(np.median(x)), p90_noncpg=float(np.quantile(x, 0.9)), max_noncpg=float(x.max()), min_noncpg=float(x.min()),
                   frac_pos_noncpg=float((x > 0).mean()), frac_neg_noncpg=float((x < 0).mean()))
        h = np.bincount(np.clip(np.floor((x + 20.0) / 0.5).astype(int), 0, NB - 1), minlength=NB)
    else:
        out.update(mean_noncpg=np.nan, med_noncpg=np.nan, p90_noncpg=np.nan, max_noncpg=np.nan, min_noncpg=np.nan, frac_pos_noncpg=np.nan, frac_neg_noncpg=np.nan)
        h = np.zeros(NB, dtype=int)
    out["n_noncpg"] = int(len(x))
    for i in range(NB):
        out[f"h{i:02d}"] = int(h[i])
    return out


def work(args):
    track, items, keep = args
    bw = _handle(track)
    res, base, fails = [], [], 0
    for key, chrom, s, e, seq in items:
        v = None
        for a in range(4):
            try:
                v = np.array(bw.values(chrom, int(s), int(e)), dtype=np.float32)
                break
            except Exception:  # transient HTTP error: reopen and retry
                time.sleep(1 + a)
                HANDLES.pop(track, None)
                bw = _handle(track)
        if v is None or len(v) != e - s:
            fails += 1
            v = np.full(e - s, np.nan, dtype=np.float32)
            ok = False
        else:
            ok = True
        d = {"key": key, "fetch_ok": ok}
        d.update(summarise(v, cpg_mask(seq)))
        res.append(d)
        if keep:
            base.append(v.astype(np.float16))
    return res, base, fails


def run(track, frame, keep):
    items = list(zip(frame.key, frame.chrom, frame.start, frame.end, frame.sequence))
    chunks = [(track, items[i : i + CHUNK], keep) for i in range(0, len(items), CHUNK)]
    res, base, fails, t1 = [], [], 0, time.time()
    with Pool(NPROC) as p:
        for i, (r, b, f) in enumerate(p.imap(work, chunks)):
            res += r
            base += b
            fails += f
            if (i + 1) % 20 == 0 or i + 1 == len(chunks):
                done = len(res)
                print(f"[{time.time()-T0:.0f}s] {track}: {done}/{len(items)} windows, {done/(time.time()-t1):.1f} win/s, failures {fails}", flush=True)
    return pd.DataFrame(res), (np.stack(base) if keep else None), fails, time.time() - t1


T = S[S.is_test].reset_index(drop=True)
# 100-way for all selected windows; per-base kept only for test windows (run test windows separately to keep per-base)
tr_part = S[~S.is_test].reset_index(drop=True)
r_tr, _, f_tr, sec_tr = run("p100", tr_part, False)
r_te, base100, f_te, sec_te = run("p100", T, True)
W = pd.concat([r_tr, r_te], ignore_index=True)
W = S[["key", "chrom", "start", "end", "split", "is_test"]].merge(W, on="key", validate="1:1")
W.to_parquet(OUT / "windows_phylop100.parquet", index=False)
np.save(OUT / "perbase_p100_test.npy", base100)
T[["key", "chrom", "start", "end"]].to_parquet(OUT / "test_windows_keys.parquet", index=False)
print("p100 done", len(W), "fetch failures", f_tr + f_te, flush=True)
SEC = {"p100_train_part": sec_tr, "p100_test_part": sec_te}

FAIL = {"p100": f_tr + f_te}
NTHR = 200 if SMOKE else 5000  # training-chromosome windows for the label-free threshold of the sensitivity tracks
TRS = tr_part.sample(min(NTHR, len(tr_part)), random_state=1).reset_index(drop=True)
for t in ("p30", "p241"):
    rt, _, ft, sect = run(t, TRS, False)
    rt.to_parquet(OUT / f"windows_{t}_trainsub.parquet", index=False)
    FAIL[t + "_trainsub"] = ft
    SEC[t + "_trainsub"] = sect
    r, bs, f, sec = run(t, T, True)
    r.to_parquet(OUT / f"windows_{t}_test.parquet", index=False)
    np.save(OUT / f"perbase_{t}_test.npy", bs)
    FAIL[t] = f
    SEC[t] = sec

# %% [markdown]
# ## Sanity checks and protocol record (these are checks on the data, not results)

# %%
chk = {}
t100 = W[W.is_test & W.fetch_ok]
chk["frac_windows_fetch_ok_p100"] = float(W.fetch_ok.mean())
chk["median_na_frac_p100"] = float(W.na_frac.median())
chk["mean_phyloP_noncpg_median_over_windows"] = float(W.mean_noncpg.median())
chk["mean_phyloP_cpg_median_over_windows"] = float(W.mean_cpg.median())
# per-base array agrees with the summary (recompute one window)
i = 0
v = base100[i].astype(np.float32)
chk["perbase_vs_summary_na_frac_absdiff"] = float(abs(np.isnan(v).mean() - r_te.na_frac.iloc[i]))
for t in ("p30", "p241"):
    a = pd.read_parquet(OUT / f"windows_{t}_test.parquet")
    both = a.merge(r_te[["key", "mean_noncpg"]], on="key", suffixes=("", "_p100"))
    ok = both.mean_noncpg.notna() & both.mean_noncpg_p100.notna()
    chk[f"spearman_window_mean_noncpg_{t}_vs_p100"] = float(both[ok][["mean_noncpg", "mean_noncpg_p100"]].corr(method="spearman").iloc[0, 1])
    chk[f"median_na_frac_{t}"] = float(a.na_frac.median())
print(json.dumps(chk, indent=1), flush=True)
json.dump({"tracks": INFO, "ntr_per_biosample": NTR, "smoke": SMOKE, "n_windows": int(len(W)), "n_test_windows": int(len(T)), "hist_edges": [-20.0, 10.0, 0.5],
           "cpg_definition": "C and G of any reference CG dinucleotide in the window sequence", "fetch_failures": FAIL, "seconds": {k: round(v) for k, v in SEC.items()},
           "checks": chk, "n_proc": NPROC, "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
