"""Experiment 67 (contextual bias): ridge-decode position and gene density from Caduceus embeddings.

Precommitted design and rules: docs/research/exp64_67_plans.md #67. This script computes and
reports per biosample; the aggregate R1 verdict is applied offline after all runs.

Usage: python probe.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional row cap (smoke only; never full)

Targets (context, not sequence signal), decoded from the cached PxALabs/irg-lm-embeddings
(caduceus_ph_pretrained and caduceus_ph_random, row-aligned with the FULL windows table):
  (a) position band: within-chromosome band index = floor(((start+end)/2) / 25 Mb).
      gene density: per-window gene count from UCSC hg38 refGene
      (https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz, verified
      reachable): number of distinct refGene genes (name2) whose [txStart, txEnd) overlaps the
      1,000 bp window; the TSS-in-window count is also reported. If the refGene fetch fails the
      fallback proxy is the number of PLS-classified windows of any biosample within +/- 1 Mb
      (from the mounted windows tables), and the proxy use is REPORTED in the JSON.
  (b) decoders: ridge regression, 5-fold CV (seed 0), per fold alpha from a grid chosen on an
      inner 80/20 split of the fold-train part; features standardised on the fold-train part.
      R^2 is reported for pretrained vs random embeddings, for: position band, gene count, TSS
      count; plus residual positional decodability = R^2 of decoding the composition-residual
      band (band minus its ridge prediction from [GC, CpG o/e, repeat fraction, Alu, L1, simple],
      the repo's feat6 composition set) from the embedding.
      R1 (per biosample): position-band R^2 (pretrained) > 0.2 AND the 95% window-bootstrap
      interval of (pretrained - random) R^2 excludes 0 => contextual bias present.
  (c) residual positional decodability vs the exp-43 stack gains: reads {bio}_cadstack.json from
      the mounted PxALabs/irg-cim-runs if the FULL (non-smoke) result exists; the stack gain is
      stacks.c2.matched_auc - stacks.c1.matched_auc at seed 0 (the Caduceus expert's contribution).
      If absent (exp 43 still running), an in-job PROXY is computed instead: fixed-config XGBoost
      experts E1' (6-mer) and E3' (embedding), logistic stack on validation probabilities, gain =
      matched AUROC(stack) - matched AUROC(E1'); the JSON records which was used. The cross-
      biosample correlation is applied offline from the three per-bio pairs.

Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows), /input/emb (PxALabs/irg-lm-embeddings),
  /input/rep (PxALabs/irg-repeat-coverage), /input/runs43 (PxALabs/irg-cim-runs).
Outputs: result JSON -> PxALabs/irg-cim-runs as contextbias67_{bio}[_smoke].json.
"""
import json, os, subprocess, sys, time, urllib.request

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "xgboost", "pyarrow", "scikit-learn", "scipy", "safetensors"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
from huggingface_hub import HfApi
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.stats import rankdata
import xgboost as xgb

tokn = os.environ["HF_TOKEN"]
RUNS_REPO = "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
api = HfApi(token=tokn)
BAND = 25_000_000
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
BOOT = 2000
REFGENE_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz"


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; rr = rankdata(p)
    return float((rr[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------- data (embeddings are row-aligned with the FULL windows table) ----------
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
EMB_P = np.load(f"/input/emb/caduceus_ph_pretrained/{bio}.npy").astype(np.float32)
EMB_R = np.load(f"/input/emb/caduceus_ph_random/{bio}.npy").astype(np.float32)
assert len(EMB_P) == len(d) and len(EMB_R) == len(d), "embedding rows not aligned with windows"
if SMOKE:  # cap per split, balanced (smoke only checks plumbing)
    keep = []
    for sp in ("train", "val", "test"):
        idx = np.where(d.split.values == sp)[0]
        pos = idx[d.label_binary.values[idx] == 1][: LIMIT // 2]
        neg = idx[d.label_binary.values[idx] == 0][: LIMIT // 2]
        keep += list(pos) + list(neg)
    keep = np.sort(np.array(keep))
    d = d.iloc[keep].reset_index(drop=True); EMB_P = EMB_P[keep]; EMB_R = EMB_R[keep]
    BOOT = 200
seqs = d.sequence.tolist(); Y = d.label_binary.values.astype(np.int64)
tr, va, te = [(d.split.values == s) for s in ("train", "val", "test")]


def cpg_oe(ss):
    out = np.zeros(len(ss), dtype=np.float32)
    for i, s in enumerate(ss):
        L = len(s); c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


gc = d.gc.values.astype(np.float32); oe = cpg_oe(seqs)
rf = pd.read_parquet("/input/rep/repeat_fractions.parquet")
rf = rf[(rf.biosample == bio) & (rf.negative_strategy == "gc_matched")]
rfd = d[["id"]].merge(rf[["id", "rep_frac", "alu_frac", "l1_frac", "simple_frac"]], on="id", how="left")
assert rfd.rep_frac.notna().all(), "repeat fractions do not cover all windows"
FEAT6 = np.stack([gc, oe, rfd.rep_frac.values, rfd.alu_frac.values,
                  rfd.l1_frac.values, rfd.simple_frac.values], axis=1).astype(np.float32)
band = (((d.start.values + d.end.values) // 2) // BAND).astype(np.float32)
print(bio, "windows", len(d), "band range", int(band.min()), int(band.max()), flush=True)


# ---------- gene density (per-window gene count from UCSC refGene) ----------
def gene_counts():
    """-> (gene_overlap_count, tss_in_window_count) per window; or None on download failure."""
    try:
        p = "/work/refGene.txt.gz"
        os.makedirs("/work", exist_ok=True)
        if not os.path.exists(p):
            print("downloading refGene ...", flush=True)
            urllib.request.urlretrieve(REFGENE_URL, p)
        t0 = time.time()
        gn = pd.read_csv(p, sep="\t", header=None, comment="#",
                         usecols=[2, 3, 4, 5, 12], names=["chrom", "strand", "txStart", "txEnd", "name2"],
                         dtype={"chrom": str})
        gn = gn[gn.chrom.isin(d.chrom.unique())]
        cnt = np.zeros(len(d), dtype=np.float32)
        tss = np.zeros(len(d), dtype=np.float32)
        dch, dst, den = d.chrom.values, d.start.values, d.end.values
        for chrom, grp in gn.groupby("chrom"):
            wid = np.where(dch == chrom)[0]
            if len(wid) == 0:
                continue
            gs = grp.txStart.values.astype(np.int64)
            ge = grp.txEnd.values.astype(np.int64)
            gname = grp.name2.values
            order = np.argsort(gs, kind="stable")
            gs, ge, gname = gs[order], ge[order], gname[order]
            tpos = np.where(grp.strand.values[order] == "+", gs, ge - 1)  # TSS per transcript
            tsorted = np.sort(tpos)
            for i in wid:
                s_, e_ = int(dst[i]), int(den[i])
                lo = np.searchsorted(gs, s_ - 3_000_000, side="left")   # longest refGene genes ~2.9 Mb
                hi = np.searchsorted(gs, e_, side="left")                # transcripts starting within the window or before it
                sel = ge[lo:hi] > s_
                cnt[i] = len(set(gname[lo:hi][sel]))
                tss[i] = np.searchsorted(tsorted, e_, side="left") - np.searchsorted(tsorted, s_, side="left")
        print(f"gene counts done ({time.time()-t0:.0f}s)", flush=True)
        return cnt, tss
    except Exception as e:
        print(f"refGene fetch/parse failed ({repr(e)[:150]}) - using the promoter-window proxy", flush=True)
        return None


gc_cnt = gene_counts()
gene_source = "ucsc_refGene_overlap"
if gc_cnt is None:
    gene_source = "proxy_pls_windows_within_1Mb"
    pos_by_chrom = {}
    for b in ("tcell", "k562", "gm12878"):
        db = pd.read_parquet(f"/input/win/{b}_gc_matched.parquet", columns=["chrom", "start", "classification"])
        pl = db[db.classification == "PLS"]
        for chrom in pl.chrom.unique():
            pos_by_chrom.setdefault(chrom, []).append(pl[pl.chrom == chrom].start.values)
    gc_cnt = np.zeros(len(d), dtype=np.float32)
    for chrom, arrs in pos_by_chrom.items():
        allp = np.sort(np.concatenate(arrs))
        wid = np.where(d.chrom.values == chrom)[0]
        for i in wid:
            s_, e_ = int(d.start.values[i]), int(d.end.values[i])
            gc_cnt[i] = np.searchsorted(allp, e_ + 1_000_000) - np.searchsorted(allp, s_ - 1_000_000)
    tss_cnt = None
else:
    gc_cnt, tss_cnt = gc_cnt
print("gene counts: mean", float(gc_cnt.mean()), "source:", gene_source, flush=True)


# ---------- ridge decode with 5-fold CV ----------
def ridge_cv(X, y, seed=0, n_folds=5):
    """Out-of-fold ridge predictions; per fold alpha chosen on an inner 80/20 split, features standardised."""
    n = len(y)
    pred = np.zeros(n, dtype=np.float32)
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    for trn, tst in kf.split(X):
        inner = KFold(5, shuffle=True, random_state=seed)
        it, iv = next(inner.split(X[trn]))  # 80/20 inner split of the fold-train part
        mu, sd = X[trn].mean(0), X[trn].std(0) + 1e-8
        best = (-1e18, None)
        for al in ALPHAS:
            rg = Ridge(alpha=al).fit((X[trn][it] - mu) / sd, y[trn][it])
            pv = rg.predict((X[trn][iv] - mu) / sd)
            r2 = 1 - np.sum((y[trn][iv] - pv) ** 2) / max(np.sum((y[trn][iv] - y[trn][it].mean()) ** 2), 1e-12)
            if r2 > best[0]:
                best = (r2, al)
        rg = Ridge(alpha=best[1]).fit((X[trn] - mu) / sd, y[trn])
        pred[tst] = rg.predict((X[tst] - mu) / sd)
    return pred


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / max(ss_tot, 1e-12))


def boot_r2_ci(y, p_pre, p_rnd, B=BOOT, seed=0):
    """Window-bootstrap CI of R^2(pretrained) - R^2(random) from out-of-fold predictions."""
    rng = np.random.default_rng(seed)
    n = len(y); diffs = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        diffs.append(r2(y[ix], p_pre[ix]) - r2(y[ix], p_rnd[ix]))
    diffs = np.array(diffs)
    return {"mean": float(diffs.mean()), "lo95": float(np.percentile(diffs, 2.5)),
            "hi95": float(np.percentile(diffs, 97.5))}


res = {"biosample": bio, "smoke": SMOKE, "n_windows": int(len(d)),
       "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
       "gene_density_source": gene_source, "band_mb": 25, "alphas": ALPHAS}

t0 = time.time()
pred_band_p, pred_band_r = ridge_cv(EMB_P, band), ridge_cv(EMB_R, band)
res["position_band"] = {"r2_pretrained": r2(band, pred_band_p), "r2_random": r2(band, pred_band_r),
                        "boot_pre_minus_rand": boot_r2_ci(band, pred_band_p, pred_band_r)}
res["position_band"]["r1_bias_present_local"] = bool(
    res["position_band"]["r2_pretrained"] > 0.2 and res["position_band"]["boot_pre_minus_rand"]["lo95"] > 0)
print("position band:", res["position_band"], f"({time.time()-t0:.0f}s)", flush=True)

# composition-residual band -> residual positional decodability
pred_band_feat6 = ridge_cv(FEAT6, band)
band_resid = band - pred_band_feat6
pr_p, pr_r = ridge_cv(EMB_P, band_resid), ridge_cv(EMB_R, band_resid)
res["residual_position_band"] = {"r2_composition_model": r2(band, pred_band_feat6),
                                 "r2_pretrained": r2(band_resid, pr_p), "r2_random": r2(band_resid, pr_r),
                                 "boot_pre_minus_rand": boot_r2_ci(band_resid, pr_p, pr_r)}
print("residual position band:", res["residual_position_band"], f"({time.time()-t0:.0f}s)", flush=True)

# gene density
pg, rg_ = ridge_cv(EMB_P, gc_cnt), ridge_cv(EMB_R, gc_cnt)
res["gene_density"] = {"r2_pretrained": r2(gc_cnt, pg), "r2_random": r2(gc_cnt, rg_),
                       "boot_pre_minus_rand": boot_r2_ci(gc_cnt, pg, rg_)}
if tss_cnt is not None:
    pt, rt = ridge_cv(EMB_P, tss_cnt), ridge_cv(EMB_R, tss_cnt)
    res["tss_count"] = {"r2_pretrained": r2(tss_cnt, pt), "r2_random": r2(tss_cnt, rt),
                        "boot_pre_minus_rand": boot_r2_ci(tss_cnt, pt, rt)}
print("gene density:", res["gene_density"], f"({time.time()-t0:.0f}s)", flush=True)

# ---------- (c) exp-43 stack gain (or in-job proxy) ----------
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


MK = matched_mask(gc[te], oe[te], Y[te]); yte = Y[te]
tri, vai, tei = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
cads = f"/input/runs43/{bio}_cadstack.json"
if os.path.exists(cads):
    cs = json.load(open(cads))
    gain = cs["stacks"]["c2"]["per_seed"]["0"]["matched_auc"] - cs["stacks"]["c1"]["per_seed"]["0"]["matched_auc"]
    res["exp43_stack_gain"] = {"method": "exp43_cadstack_json", "gain": float(gain),
                                "c2_matched_auc": cs["stacks"]["c2"]["per_seed"]["0"]["matched_auc"],
                                "c1_matched_auc": cs["stacks"]["c1"]["per_seed"]["0"]["matched_auc"]}
    print("exp43 stack gain (from cadstack JSON):", res["exp43_stack_gain"], flush=True)
else:
    print("exp43 cadstack JSON not present; computing the in-job PROXY stack gain", flush=True)
    LUT = np.full(256, 4, dtype=np.uint8)
    for i, c in enumerate("ACGT"): LUT[ord(c)] = i
    XI = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])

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

    KM = kmer_features(XI)
    XGBP = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda",
            "max_depth": 8, "learning_rate": 0.1, "subsample": 0.6, "colsample_bytree": 0.1,
            "min_child_weight": 5, "reg_lambda": 100.0, "seed": 0, "max_bin": 128}

    def fit_xgb(X):
        dtr = xgb.QuantileDMatrix(X[tri], Y[tri], max_bin=128)
        dva = xgb.QuantileDMatrix(X[vai], Y[vai], ref=dtr, max_bin=128)
        dte_ = xgb.QuantileDMatrix(X[tei], ref=dtr, max_bin=128)
        bst = xgb.train(XGBP, dtr, num_boost_round=1000, evals=[(dva, "val")],
                        early_stopping_rounds=50, verbose_eval=False)
        bi = int(bst.best_iteration) + 1
        return (bst.predict(dva, iteration_range=(0, bi)), bst.predict(dte_, iteration_range=(0, bi)))

    pv1, pt1 = fit_xgb(KM)
    pv3, pt3 = fit_xgb(EMB_P)
    from sklearn.linear_model import LogisticRegression
    # stack fitted on VALIDATION probabilities (honest out-of-sample for both experts), applied to test
    stk = LogisticRegression(penalty=None, max_iter=2000).fit(np.stack([pv1, pv3], 1), Y[vai])
    pts = stk.predict_proba(np.stack([pt1, pt3], 1))[:, 1]
    a1, ast = fast_auc(yte[MK], pt1[MK]), fast_auc(yte[MK], pts[MK])
    res["exp43_stack_gain"] = {"method": "injob_proxy_fixed_config_xgb", "gain": float(ast - a1),
                                "e1prime_matched_auc": a1, "stack_matched_auc": ast,
                                "note": "exp43 full results not on the Hub yet; proxy per the plan's fallback discipline"}
    print("proxy stack gain:", res["exp43_stack_gain"], flush=True)

res["r1"] = {"position_band_bias_present_local": res["position_band"]["r1_bias_present_local"],
             "rule": "R^2_pre > 0.2 AND bootstrap CI of (pretrained-random) excludes 0"}
res["part_c_pair"] = {"residual_position_r2_pretrained": res["residual_position_band"]["r2_pretrained"],
                      "stack_gain": res["exp43_stack_gain"]["gain"],
                      "stack_gain_method": res["exp43_stack_gain"]["method"]}

jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}contextbias67_{bio}.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp67 contextual bias {bio}{' smoke' if SMOKE else ''}")
print(json.dumps(res, indent=1)[:2500], flush=True)
print("DONE", flush=True)
