"""Experiment 41 (mini multi-track): build per-window ENCODE track labels for one biosample.

Precommitted design: docs/research/minitrack_plan.md (section 2).
Pinned ENCODE bigWig files (accessions + md5s): docs/research/minitrack_tracks.md, pinned by
tools/pin_tracks.py; embedded verbatim below. Any md5 mismatch aborts the job.

Usage: python labels.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional row cap (smoke only; never for the full run)
Input mounted read-only: /input/win (PxALabs/irg-lm-windows, {bio}_gc_matched.parquet).
Downloads the 5 pinned bigWigs from https://www.encodeproject.org/files/{acc}/@@download/{acc}.bigWig,
computes the per-window mean signal over the benchmark's 1,000 bp windows (chrom/start/end),
log1p-transforms, then standardises per track, and uploads {bio}_tracklabels.parquet to
PxALabs/irg-multitrack-labels (new private dataset) with a {bio}_labels_meta.json sidecar.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert bio in ("tcell", "k562", "gm12878") and (LIMIT is None or LIMIT > 0)
SMOKE = LIMIT is not None

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas",
                   "numpy", "pyarrow", "pyBigWig"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd, pyBigWig
from huggingface_hub import HfApi

LABELS_REPO = "PxALabs/irg-multitrack-labels"
# Pinned tracks (docs/research/minitrack_tracks.md, pinned 2026-12-23): track -> (accession, md5)
PINNED = {
    "tcell": {"dnase":   ("ENCFF563KPE", "6a3a04770a2b863d66f375e9f717fbd0"),
              "h3k4me3": ("ENCFF220LVT", "196c6282b4ec784f8e30f5296819566a"),
              "h3k4me1": ("ENCFF140MBA", "e0c94b3cfea02ecc5b59818319462de1"),
              "h3k27ac": ("ENCFF966FLQ", "fd68ff372560197c347c87949eb05165"),
              "h3k27me3": ("ENCFF499VWN", "22c4ea7ab30115d585d1f2fcdd4138d5")},
    "k562":  {"dnase":   ("ENCFF105WQJ", "59122eb1e3df57a17d8e8abe922528ee"),
              "h3k4me3": ("ENCFF949BXN", "e81c0acc0260aaefc2bd21506f72cc3c"),
              "h3k4me1": ("ENCFF761XBZ", "8b5260937a5d77f66fbc89975bbb02b9"),
              "h3k27ac": ("ENCFF779QTH", "81aaf56e59eaa1c9742b5e0c8216860f"),
              "h3k27me3": ("ENCFF517ZXO", "183a215109a7a32ff80022b993c5811a")},
    "gm12878": {"dnase": ("ENCFF594DFV", "824ad3159f814720c4cd1922ccfe507b"),
                "h3k4me3": ("ENCFF280PUF", "b9fd65b0f456160a56cdcec9ac99582e"),
                "h3k4me1": ("ENCFF304YFO", "b78a2306682d9914e295be16f4ab95e8"),
                "h3k27ac": ("ENCFF716VWO", "27d5486e54b34575a71a8a9bf01ca01f"),
                "h3k27me3": ("ENCFF634WJP", "9e4490915601e61e977f835a39e330d3")},
}
api = HfApi(token=os.environ["HF_TOKEN"])


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def download(acc, want_md5):
    path = f"/tmp/{acc}.bigWig"
    if os.path.exists(path) and md5sum(path) == want_md5:
        print(f"{acc}: cached, md5 ok", flush=True)
        return path
    url = f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bigWig"
    print(f"{acc}: downloading {url}", flush=True)
    urllib.request.urlretrieve(url, path)
    got = md5sum(path)
    if got != want_md5:  # abort on mismatch, per the pinned-file rule
        raise SystemExit(f"MD5 MISMATCH for {acc}: expected {want_md5}, got {got} - aborting")
    print(f"{acc}: md5 ok", flush=True)
    return path


d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
if SMOKE:  # cap per split, balanced (same rule as train.py, so smoke train can reuse this file)
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    d = d.iloc[np.sort(keep)].reset_index(drop=True)
print(bio, "windows", len(d), "splits", d.split.value_counts().to_dict(), flush=True)

out = d[["chrom", "start", "end", "split"]].copy()
stats_meta = {"biosample": bio, "smoke": SMOKE, "n_windows": int(len(d)), "tracks": {}}
for track, (acc, want_md5) in PINNED[bio].items():
    t0 = time.time()
    p = download(acc, want_md5)
    bw = pyBigWig.open(p)
    vals = np.empty(len(d), dtype=np.float64)
    chroms, starts, ends = d.chrom.values, d.start.values, d.end.values
    for i in range(len(d)):
        v = bw.values(str(chroms[i]), int(starts[i]), int(ends[i]))  # per-base signal
        a = np.array(v, dtype=np.float64)
        a = np.nan_to_num(a, nan=0.0)  # unmapped bases contribute 0 signal
        vals[i] = a.mean()
    bw.close()
    lp = np.log1p(np.clip(vals, 0, None))  # log1p of per-window mean signal
    mu, sd = float(lp.mean()), float(lp.std())
    out[f"{track}_log1p"] = lp.astype(np.float32)
    out[f"{track}_std"] = ((lp - mu) / max(sd, 1e-8)).astype(np.float32)  # per-track standardised
    stats_meta["tracks"][track] = {"accession": acc, "md5": want_md5, "log1p_mean": mu, "log1p_std": sd}
    print(f"{track} ({acc}): mean log1p {mu:.4f} sd {sd:.4f} raw range [{vals.min():.3f}, {vals.max():.3f}] ({time.time()-t0:.0f}s)", flush=True)

pfx = "smoke_" if SMOKE else ""
out.to_parquet("labels.parquet", index=False)
api.upload_file(path_or_fileobj="labels.parquet", path_in_repo=f"{pfx}{bio}_tracklabels.parquet",
                repo_id=LABELS_REPO, repo_type="dataset", commit_message=f"exp41 {bio} track labels" + (" (smoke)" if SMOKE else ""))
with open("meta.json", "w") as fh:
    json.dump(stats_meta, fh, indent=1)
api.upload_file(path_or_fileobj="meta.json", path_in_repo=f"{pfx}{bio}_labels_meta.json",
                repo_id=LABELS_REPO, repo_type="dataset", commit_message=f"exp41 {bio} labels meta" + (" (smoke)" if SMOKE else ""))
print(json.dumps(stats_meta, indent=1), flush=True)
print("DONE", flush=True)
