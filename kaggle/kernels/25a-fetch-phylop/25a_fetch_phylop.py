# %% [markdown]
# # 25a - remote phyloP queries for the 1 kb windows (CPU only; internet on; nothing large is downloaded)
#
# Queries UCSC bigWig files with pyBigWig over HTTP range requests (the files are 8-10 GB; only the blocks that overlap each window are transferred):
#   phyloP100way (hg38 goldenPath/phyloP100way), phyloP30way, Zoonomia 241-way mammals (goldenPath/hg38/cactus241way/cactus241way.phyloP.bw).
# Verified before writing this notebook with `curl -r 0-15` (HTTP 206, Content-Range total 9,870,053,206 / 8,400,229,101 / 9,644,660,543 bytes, bigWig magic 0x888FFC26).
# Windows (hg38 = GRCh38 coordinates, 0-based half-open as in the tables):
#   * 100-way: ALL test windows (chr19-22), NVA validation windows and NTR training windows per biosample (seeded random subsamples; the training subsample is what the
#     notebook-25 models are trained on); per-window summaries; per-base values for test windows.
#   * 30-way and 241-way: only the attribution sample (up to NATTR positives and NATTR negatives per biosample from the test windows, seeded), per-base values, plus a
#     5,000-window training-chromosome subsample (summaries only) so that the "conserved" threshold of those tracks is also fitted on training chromosomes.
# The sign of phyloP is kept; NaN (no alignment) is kept as NaN and counted. CpG status is read from the window's own reference sequence (C of a CG and the G of a CG).
# Robustness: HTTP requests can hang or be throttled, so a watchdog restarts the process pool when no chunk completes for 5 minutes, and windows that failed are retried once.
# Output: a small table (windows_phylop100.parquet, per-window summaries and a 60-bin histogram of non-CpG values) and per-base float16 arrays.
# No label is used to choose windows other than the test attribution sample being balanced by label. Conservation is not a label anywhere in this project.

# %%
import glob, json, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# The manylinux wheel for Python 3.13 is built WITHOUT libcurl (pyBigWig.remote == 0, remote open fails: seen in Kaggle v1-v3 of this kernel),
# so build from source against the system libcurl headers.
subprocess.run("apt-get install -y -q libcurl4-openssl-dev > /dev/null 2>&1", shell=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-binary", "pyBigWig", "--force-reinstall", "--no-cache-dir", "pyBigWig"], check=True)
import pyBigWig  # noqa: E402

assert pyBigWig.remote == 1, "pyBigWig built without remote (libcurl) support"

T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
NTR = 400 if SMOKE else 15000  # training windows per biosample
NVA = 200 if SMOKE else 5000  # validation windows per biosample
NATTR = 300 if SMOKE else 4000  # attribution windows per label per biosample (from test windows)
NTHR = 200 if SMOKE else 5000  # training-chromosome windows for the threshold of the sensitivity tracks
SMOKE_TEST_CAP = 300  # per biosample, smoke only
NPROC = 8
CHUNK = 100
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38"
TRACKS = {
    "p100": f"{BASE}/phyloP100way/hg38.phyloP100way.bw",
    "p30": f"{BASE}/phyloP30way/hg38.phyloP30way.bw",
    "p241": f"{BASE}/cactus241way/cactus241way.phyloP.bw",
}
NB = 60  # histogram: 60 bins of width 0.5 on [-20, 10]
print("smoke", SMOKE, "procs", NPROC, flush=True)

# %% [markdown]
# ## Verify the three remote files again from inside Kaggle (range request + header + chromosomes)

# %%
import requests


def open_bw(u):
    """pyBigWig remote open with retries; falls back from https to http (public reference tracks)."""
    err = None
    for url in (u, u.replace("https://", "http://")):
        for a in range(4):
            try:
                h = pyBigWig.open(url)
                if h is not None:
                    return h
            except Exception as e:  # noqa: BLE001
                err = repr(e)
            time.sleep(3 * (a + 1))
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
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet", columns=["id", "chrom", "start", "end", "split", "sequence", "label_binary"])
    d["biosample"] = b
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D["chrom"] = D.chrom.astype(str).map(lambda c: c if c.startswith("chr") else "chr" + c)
assert D.chrom.isin(["chr%d" % i for i in range(1, 23)] + ["chrX", "chrY"]).all(), D.chrom.unique()
assert (D.end - D.start == 1000).all() and (D.sequence.str.len() == 1000).all()
D["key"] = D.chrom + ":" + D.start.astype(str) + "-" + D.end.astype(str)
assert (D.groupby("chrom").split.nunique() == 1).all()
print("rows", len(D), "unique windows", D.key.nunique(), D.groupby(["biosample", "split"]).size().unstack().to_dict("index"), flush=True)
sel, attr = [], []
for b in ["tcell", "k562", "gm12878"]:
    d = D[D.biosample == b]
    te = d[d.split == "test"]
    va = d[d.split == "val"]
    tr = d[d.split == "train"]
    if SMOKE:
        te = te.sample(min(len(te), SMOKE_TEST_CAP), random_state=0)
    sel += [te, va.sample(min(NVA, len(va)), random_state=0), tr.sample(min(NTR, len(tr)), random_state=0)]
    for lab in (1, 0):  # attribution sample: balanced by label, seeded
        g = te[te.label_binary == lab]
        attr.append(g.sample(min(len(g), NATTR), random_state=0))
S = pd.concat(sel).drop_duplicates("key").sort_values(["chrom", "start"]).reset_index(drop=True)
S["is_test"] = S.split.eq("test")
A = pd.concat(attr).drop_duplicates("key").sort_values(["chrom", "start"]).reset_index(drop=True)
assert A.key.isin(S.key).all()
print("selected windows", len(S), "of which test", int(S.is_test.sum()), "attribution windows", len(A), flush=True)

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
    res, base = [], []
    for key, chrom, s, e, seq in items:
        v = None
        for a in range(3):
            try:
                v = np.array(_handle(track).values(chrom, int(s), int(e)), dtype=np.float32)
                break
            except Exception:  # noqa: BLE001  transient HTTP / open error: reopen next time
                HANDLES.pop(track, None)
                time.sleep(2 + 3 * a)
        ok = v is not None and len(v) == e - s
        if not ok:
            v = np.full(e - s, np.nan, dtype=np.float32)
        d = {"key": key, "fetch_ok": bool(ok)}
        d.update(summarise(v, cpg_mask(seq)))
        res.append(d)
        if keep:
            base.append(v.astype(np.float16))
    return res, base


def run_pass(track, items, keep, nproc):
    chunks = [(track, items[i : i + CHUNK], keep) for i in range(0, len(items), CHUNK)]
    done, attempt, t1, last = {}, 0, time.time(), time.time()
    while len(done) < len(chunks) and attempt < 4:
        pool = Pool(max(2, nproc >> attempt))
        ars = {i: pool.apply_async(work, (chunks[i],)) for i in range(len(chunks)) if i not in done}
        stalled = False
        lastprint = 0
        while len(done) < len(chunks):
            time.sleep(5)
            for i, ar in ars.items():
                if i not in done and ar.ready():
                    try:
                        done[i] = ar.get()
                        last = time.time()
                    except Exception as e:  # noqa: BLE001
                        print("chunk error", i, repr(e)[:200], flush=True)
                        n_i = len(chunks[i][1])
                        done[i] = ([{"key": k, "fetch_ok": False} for k, *_ in chunks[i][1]], [np.full(1000, np.nan, dtype=np.float16)] * n_i if keep else [])
            if len(done) == len(chunks):
                break
            if time.time() - last > 300:
                stalled = True
                break
            if time.time() - lastprint > 120:
                lastprint = time.time()
                n = sum(len(done[i][0]) for i in done)
                print(f"[{time.time()-T0:.0f}s] {track}: {n}/{len(items)} windows, {n/(time.time()-t1):.1f} win/s", flush=True)
        pool.terminate()
        pool.join()
        if stalled:
            attempt += 1
            last = time.time()
            print(f"[{time.time()-T0:.0f}s] {track}: watchdog restart {attempt}, {len(done)}/{len(chunks)} chunks done", flush=True)
    res = [r for i in sorted(done) for r in done[i][0]]
    base = [b for i in sorted(done) for b in done[i][1]]
    return res, base


def run(track, frame, keep):
    items = list(zip(frame.key, frame.chrom, frame.start, frame.end, frame.sequence))
    t1 = time.time()
    res, base = run_pass(track, items, keep, NPROC)
    byk = {r["key"]: (r, base[i] if keep else None) for i, r in enumerate(res)}
    redo = [it for it in items if it[0] not in byk or not byk[it[0]][0]["fetch_ok"]]
    print(f"[{time.time()-T0:.0f}s] {track}: first pass {len(items)-len(redo)}/{len(items)} ok; retrying {len(redo)}", flush=True)
    if redo:
        time.sleep(60)
        r2, b2 = run_pass(track, redo, keep, max(2, NPROC // 2))
        for i, r in enumerate(r2):
            if r["fetch_ok"]:
                byk[r["key"]] = (r, b2[i] if keep else None)
    out_res, out_base, fails = [], [], 0
    for it in items:
        r, bb = byk.get(it[0], ({"key": it[0], "fetch_ok": False}, np.full(1000, np.nan, dtype=np.float16)))
        fails += 0 if r["fetch_ok"] else 1
        out_res.append(r)
        if keep:
            out_base.append(bb)
    print(f"[{time.time()-T0:.0f}s] {track}: done, {len(items)} windows, failures {fails}, {len(items)/(time.time()-t1):.1f} win/s", flush=True)
    return pd.DataFrame(out_res), (np.stack(out_base) if keep else None), fails, time.time() - t1


T = S[S.is_test].reset_index(drop=True)
tr_part = S[~S.is_test].reset_index(drop=True)
r_tr, _, f_tr, sec_tr = run("p100", tr_part, False)
r_te, base100, f_te, sec_te = run("p100", T, True)
W = pd.concat([r_tr, r_te], ignore_index=True)
W = S[["key", "chrom", "start", "end", "split", "is_test"]].merge(W, on="key", validate="1:1")
W.to_parquet(OUT / "windows_phylop100.parquet", index=False)
np.save(OUT / "perbase_p100_test.npy", base100)
T[["key", "chrom", "start", "end"]].to_parquet(OUT / "test_windows_keys.parquet", index=False)
A[["key", "chrom", "start", "end", "biosample", "label_binary"]].to_parquet(OUT / "attr_windows_keys.parquet", index=False)
print("p100 done", len(W), "fetch failures", f_tr + f_te, flush=True)
SEC = {"p100_train_val_part": sec_tr, "p100_test_part": sec_te}
FAIL = {"p100": f_tr + f_te}

TRS = tr_part[tr_part.split == "train"].sample(min(NTHR, int((tr_part.split == "train").sum())), random_state=1).reset_index(drop=True)
for t in ("p30", "p241"):
    rt, _, ft, sect = run(t, TRS, False)
    rt.to_parquet(OUT / f"windows_{t}_trainsub.parquet", index=False)
    r, bs, f, sec = run(t, A, True)
    r.to_parquet(OUT / f"windows_{t}_attr.parquet", index=False)
    np.save(OUT / f"perbase_{t}_attr.npy", bs)
    FAIL[t + "_trainsub"], FAIL[t + "_attr"] = ft, f
    SEC[t + "_trainsub"], SEC[t + "_attr"] = sect, sec

# %% [markdown]
# ## Sanity checks and protocol record (these are checks on the data, not results)

# %%
chk = {}
chk["frac_windows_fetch_ok_p100"] = float(W.fetch_ok.mean())
chk["median_na_frac_p100"] = float(W.na_frac.median())
chk["mean_phyloP_noncpg_median_over_windows"] = float(W.mean_noncpg.median())
chk["mean_phyloP_cpg_median_over_windows"] = float(W.mean_cpg.median())
i = 0
chk["perbase_vs_summary_na_frac_absdiff"] = float(abs(np.isnan(base100[i].astype(np.float32)).mean() - r_te.na_frac.iloc[i]))
for t in ("p30", "p241"):
    a = pd.read_parquet(OUT / f"windows_{t}_attr.parquet")
    both = a.merge(W[["key", "mean_noncpg"]], on="key", suffixes=("", "_p100"))
    ok = both.mean_noncpg.notna() & both.mean_noncpg_p100.notna()
    chk[f"spearman_window_mean_noncpg_{t}_vs_p100"] = float(both[ok][["mean_noncpg", "mean_noncpg_p100"]].corr(method="spearman").iloc[0, 1])
    chk[f"median_na_frac_{t}"] = float(a.na_frac.median())
print(json.dumps(chk, indent=1), flush=True)
json.dump({"tracks": INFO, "ntr_per_biosample": NTR, "nva_per_biosample": NVA, "nattr_per_label_per_biosample": NATTR, "nthr": NTHR, "smoke": SMOKE, "n_windows": int(len(W)),
           "n_test_windows": int(len(T)), "n_attr_windows": int(len(A)), "hist_edges": [-20.0, 10.0, 0.5], "cpg_definition": "C and G of any reference CG dinucleotide in the window sequence",
           "fetch_failures": FAIL, "seconds": {k: round(v) for k, v in SEC.items()}, "checks": chk, "n_proc": NPROC, "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
