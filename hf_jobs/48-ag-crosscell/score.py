"""Experiment 48: cross-cell-type AlphaGenome conditioning on one biosample's test windows.

Precommitted design and rules: docs/research/exp46_48_plans.md section 48 (extends experiment 40,
docs/research/alphagenome_baseline_plan.md; API protocol verbatim from hf_jobs/40-alphagenome/score.py).
This script scores and reports; the aggregate verdict (R1/R2 across biosamples) is applied after
all three biosamples are scored.

Usage: python score.py BIOSAMPLE [LIMIT]
  BIOSAMPLE: tcell | k562 | gm12878      LIMIT: optional test-row cap (smoke only; never the full run)
Needs secrets ALPHAGENOME_API_KEY and HF_TOKEN. Inputs mounted read-only: /input/win
(PxALabs/irg-lm-windows; contains all three biosamples' parquets).

(a) Each test window of THIS biosample is scored with ONE predict_interval call requesting the
    DNASE output for ALL THREE biosamples' ontology terms (tcell CL:0000900, k562 EFO:0002067,
    gm12878 EFO:0002784), per-window means over the 1,000 bp window (exp 40 protocol). The two
    other terms are the cross-cell scores.
(b) Variant scoring of common SNPs is SKIPPED and recorded: no dbSNP/rsID source is available
    in-job (the windows parquet has no rsIDs; dbSNP is not mounted or downloadable at this scale),
    which is the plan's pre-specified fallback ("else skip (b) and record it").

Within-cell scores: taken from PxALabs/irg-alphagenome-scores {bio}_scores.csv (exp 40; aligned by
window id) when that file exists; if it is missing (exp 40 still uploading) the within-cell scores
from the same in-job API calls are used instead (identical protocol), and when both exist the
agreement is reported. The cached xgb6_prob column of that CSV is reused; if the CSV is missing the
6-mer XGBoost is re-run in-job, on GPU (32-trial validation search, exp 40 protocol).

Metrics (GC+CpG 8x8 matched subsets, matched_mask verbatim):
  - within-cell AUROC vs each cross-cell AUROC and the best cross-cell, full and matched;
  - R1: paired window bootstrap (B=2000, seed 0) of within minus best-cross on the matched set;
  - specificity contrast restricted to run-19-style biosample-specific windows: D1 flags derived
    from the parquet accessions (positive window whose accession is absent from both other
    biosamples' positive windows AND no different-accession positive window of another biosample
    overlaps >= 50% of its 1 kb window; shared = accession present in all three);
  - run-19 D1 task: biosample-specific positives vs shared-all-3 positives, GC+CpG matched,
    AUROC of the within / cross / per-window-contrast scores;
  - R2 (reported): Spearman rank correlation between the per-window AlphaGenome specificity
    contrast (within minus best cross) and the D1 specificity flag.

Outputs: per-window scores -> PxALabs/irg-alphagenome-scores as {bio}_crosscell_scores[_smoke].csv;
result JSON -> PxALabs/irg-cim-runs as [{pfx}]{bio}_agcrosscell.json.
"""
import json, os, subprocess, sys, time

tokn = os.environ["HF_TOKEN"]
SCORES_REPO, RUNS_REPO = "PxALabs/irg-alphagenome-scores", "PxALabs/irg-cim-runs"
bio = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SMOKE = LIMIT is not None
PFX = "smoke_" if SMOKE else ""
TERMS = {"tcell": "CL:0000900", "k562": "EFO:0002067", "gm12878": "EFO:0002784"}
assert bio in TERMS and (LIMIT is None or LIMIT > 0)
term_w = TERMS[bio]
others = [b for b in TERMS if b != bio]
term_c = [TERMS[b] for b in others]
all_terms = [TERMS[b] for b in ("tcell", "k562", "gm12878")]
OUTFILE = f"{bio}_crosscell_scores" + ("_smoke" if SMOKE else "") + ".csv"

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "alphagenome<2", "huggingface_hub", "pandas", "numpy", "pyarrow", "xgboost", "scikit-learn", "scipy"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from alphagenome.models import dna_client
from alphagenome.data import genome
from scipy.stats import rankdata, spearmanr
import xgboost as xgb

api = HfApi(token=tokn)
dna_model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])


def jdump(o, p):
    with open(p, "w") as fh: json.dump(o, fh, indent=1)

d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
te = d[d.split == "test"].reset_index(drop=True)
if SMOKE:
    pos = te[te.label_binary == 1].head(LIMIT // 2)
    neg = te[te.label_binary == 0].head(LIMIT // 2)
    te = pd.concat([pos, neg]).reset_index(drop=True)
print(bio, "scoring", len(te), "test windows with terms", all_terms, flush=True)


def score_window(row):
    """One API call per window, all three ontology terms; per-term mean over the 1 kb window."""
    iv = genome.Interval(chromosome=row.chrom, start=int(row.start), end=int(row.end)).resize(dna_client.SEQUENCE_LENGTH_1MB)
    for attempt in range(8):
        try:
            out = dna_model.predict_interval(interval=iv, requested_outputs=[dna_client.OutputType.DNASE], ontology_terms=all_terms)
            dn = out.dnase
            vals = dn.values  # (L, n_tracks)
            if vals.shape[1] == 0:
                raise ValueError("no DNASE track returned")
            # per-term track lookup: ontology_curie is exact ("CL:0000900"); "name" is prefixed
            # ("CL:0000900 DNase-seq"); if neither identifies the tracks and their count matches
            # the request, the request order is used (observed: tracks come back in request order)
            curies = dn.metadata["ontology_curie"].astype(str).tolist() if "ontology_curie" in dn.metadata else []
            names = dn.metadata["name"].astype(str).tolist() if "name" in dn.metadata else []
            labels = curies if all(t in curies for t in all_terms) else ([n for n in names])
            if all(t in labels for t in all_terms):
                ti = {t: labels.index(t) for t in all_terms}
            elif vals.shape[1] == len(all_terms):
                ti = {t: i for i, t in enumerate(all_terms)}
            else:
                raise ValueError(f"cannot identify tracks for terms; curies={curies[:5]} names={names[:5]} n_tracks={vals.shape[1]}")
            c = (dn.interval.start + dn.interval.end) // 2  # window centre within the returned interval
            lo, hi = c - 500, c + 500
            lo_off, hi_off = max(lo - dn.interval.start, 0), min(hi - dn.interval.start, vals.shape[0])
            return {t: float(np.mean(vals[lo_off:hi_off, ti[t]])) for t in all_terms}
        except Exception as e:
            if attempt == 7:
                raise
            wait = min(2 ** attempt * 5, 300)
            print(f"  retry {attempt} after {wait}s: {repr(e)[:120]}", flush=True)
            time.sleep(wait)


t0, done = time.time(), 0
rows_out = []
for i, row in te.iterrows():
    s = score_window(row)
    rows_out.append(s)
    done += 1
    if done % 50 == 0:
        el = time.time() - t0
        print(f"{done}/{len(te)} rate={done/el*3600:.0f}/h eta={el/done*(len(te)-done)/60:.0f}min", flush=True)
    if done % 2000 == 0:  # periodic checkpoint
        pd.DataFrame({"id": te.id.values[:done], "label_binary": te.label_binary.values[:done],
                      **{t: [r_[t] for r_ in rows_out] for t in all_terms}}).to_csv(OUTFILE, index=False)
        print("checkpoint saved", flush=True)

res_df = pd.DataFrame({"id": te.id, "label_binary": te.label_binary.values, "gc": te.gc.values,
                       "chrom": te.chrom.values, "start": te.start.values, "end": te.end.values,
                       "accession": te.accession.values,
                       **{f"ag_{t}": [r_[t] for r_ in rows_out] for t in all_terms}})
score_seconds = time.time() - t0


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


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


yte = te.label_binary.values.astype(np.int64)
seqs = te.sequence.tolist()
MK = matched_mask(te.gc.values.astype(np.float32), cpg_oe(seqs), yte)
print(bio, "test", len(te), "matched", MK.sum(), flush=True)

# ---------- within-cell scores: exp-40 CSV when present, else the in-job ones (same protocol) ----------
within_source, within_csv_corr = "in-job", None
csv_df = None
try:
    p = hf_hub_download(SCORES_REPO, f"{bio}_scores" + ("_smoke" if SMOKE else "") + ".csv", repo_type="dataset", token=tokn)
    csv_df = pd.read_csv(p)
    print("exp-40 within-cell CSV loaded:", len(csv_df), "rows", flush=True)
except Exception as e:
    print("exp-40 within-cell CSV miss (using in-job within scores):", repr(e)[:120], flush=True)

if csv_df is not None:
    m = te.id.map(dict(zip(csv_df.id, csv_df.ag_dnase_mean)))
    n_missing = int(m.isna().sum())
    if n_missing == 0:
        res_df["within"] = m.values
        within_source = f"irg-alphagenome-scores/{bio}_scores.csv"
    else:
        print(f"CSV covers {len(te)-n_missing}/{len(te)} windows; missing filled in-job", flush=True)
        fill = pd.Series({t: i for i, t in zip(te.id, [r_[term_w] for r_ in rows_out])})
        res_df["within"] = m.fillna(te.id.map(fill)).values
        within_source = f"irg-alphagenome-scores/{bio}_scores.csv + in-job fill ({n_missing})"
    both = res_df["within"].values.astype(float), np.array([r_[term_w] for r_ in rows_out], dtype=float)
    within_csv_corr = float(np.corrcoef(both[0], both[1])[0, 1])
else:
    res_df["within"] = [r_[term_w] for r_ in rows_out]

for b, t in zip(others, term_c):
    res_df[f"cross_{b}"] = [r_[t] for r_ in rows_out]

# ---------- xgb6: reuse the cached column when present; else re-run on GPU (exp 40 protocol) ----------
xgb6_source, xgb6_val = "cached", None
if csv_df is not None and "xgb6_prob" in csv_df.columns:
    m = te.id.map(dict(zip(csv_df.id, csv_df.xgb6_prob)))
    if m.isna().sum() == 0:
        res_df["xgb6_prob"] = m.values
    else:
        csv_df = None  # incomplete cache -> recompute
if csv_df is None or "xgb6_prob" not in res_df.columns:
    dall = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
    if SMOKE:
        keep = []
        for sp in ("train", "val", "test"):
            idx = np.where(dall.split.values == sp)[0]
            pos = idx[dall.label_binary.values[idx] == 1][: LIMIT // 2]
            neg = idx[dall.label_binary.values[idx] == 0][: LIMIT // 2]
            keep += list(pos) + list(neg)
        dall = dall.iloc[np.sort(keep)].reset_index(drop=True)
    LUT = np.full(256, 4, dtype=np.uint8)
    for i, c in enumerate("ACGT"): LUT[ord(c)] = i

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

    XI_all = np.stack([LUT[np.frombuffer(s.encode(), dtype=np.uint8)] for s in dall.sequence])
    KM = kmer_features(XI_all)
    Y = dall.label_binary.values.astype(np.int64)
    trm, vam = (dall.split.values == "train"), (dall.split.values == "val")
    te_ids = dall.id.values[dall.split.values == "test"]
    dtr = xgb.QuantileDMatrix(KM[trm], Y[trm], max_bin=128)
    dva = xgb.QuantileDMatrix(KM[vam], Y[vam], ref=dtr, max_bin=128)
    dte = xgb.QuantileDMatrix(KM[dall.split.values == "test"], ref=dtr, max_bin=128)
    rng = np.random.default_rng(2301); best = (-1, None, None)

    def loguni(rg, lo, hi): return float(np.exp(rg.uniform(np.log(lo), np.log(hi))))
    for i in range(2 if SMOKE else 32):
        c = {"max_depth": int(rng.integers(3, 11)), "learning_rate": loguni(rng, 0.03, 0.3),
             "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": loguni(rng, 0.05, 0.6),
             "min_child_weight": loguni(rng, 1, 30), "reg_lambda": loguni(rng, 0.5, 100),
             "reg_alpha": loguni(rng, 1e-3, 10), "gamma": loguni(rng, 1e-3, 1.0)}
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": 1000 + i, "max_bin": 128, **c}
        bst = xgb.train(p, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
        if bst.best_score > best[0]:
            best = (float(bst.best_score), i, bst.predict(dte, iteration_range=(0, int(bst.best_iteration) + 1)))
    xgb6_source, xgb6_val = "in-job-gpu", best[0]
    xgb_map = dict(zip(te_ids, best[2]))
    res_df["xgb6_prob"] = te.id.map(xgb_map).values
    assert res_df.xgb6_prob.notna().all(), "xgb6 alignment failed"

px = res_df.xgb6_prob.values
pw = res_df.within.values.astype(float)
pc = {b: res_df[f"cross_{b}"].values.astype(float) for b in others}


def pair_ci(y_full, pa, pb, mask):
    """Paired window bootstrap of AUROC(pb) - AUROC(pa) over the masked subset (B=2000, seed 0)."""
    y, a, b = y_full[mask], pa[mask], pb[mask]
    brng = np.random.default_rng(0); n = len(y); gaps = []
    for _ in range(2000):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        gaps.append(fast_auc(yy, b[ix]) - fast_auc(yy, a[ix]))
    gaps = np.array(gaps)
    return {"point": float(fast_auc(y, b) - fast_auc(y, a)), "lo": float(np.percentile(gaps, 2.5)), "hi": float(np.percentile(gaps, 97.5))}


res = {"exp": 48, "biosample": bio, "smoke": SMOKE,
       "n": {"test": int(len(te)), "matched_test": int(MK.sum())},
       "terms": {"within": term_w, "cross": dict(zip(others, term_c))},
       "within_source": within_source, "within_csv_vs_injob_pearson": within_csv_corr,
       "api_seconds": round(score_seconds, 1), "xgb6_source": xgb6_source, "xgb6_val_auc": xgb6_val,
       "within_auc": {"full": fast_auc(yte, pw), "matched": fast_auc(yte[MK], pw[MK])},
       "xgb6_auc": {"full": fast_auc(yte, px), "matched": fast_auc(yte[MK], px[MK])}}
res["cross_auc"] = {b: {"full": fast_auc(yte, pc[b]), "matched": fast_auc(yte[MK], pc[b][MK])} for b in others}
best_cross = max(others, key=lambda b: res["cross_auc"][b]["matched"])
res["best_cross"] = {"biosample": best_cross, "term": TERMS[best_cross], "matched_auc": res["cross_auc"][best_cross]["matched"]}
res["r1_within_minus_bestcross_matched"] = pair_ci(yte, pc[best_cross], pw, MK)  # rule R1
res["within_minus_xgb6_matched"] = pair_ci(yte, px, pw, MK)                    # reported
res["bestcross_minus_xgb6_matched"] = pair_ci(yte, px, pc[best_cross], MK)      # reported

# ---------- run-19-style D1 biosample-specific flags from the parquet accessions ----------
def d1_flags():
    """positive test windows -> 1 only-in-this-biosample, 0 shared-all-3, -1 ambiguous;
    negatives -> NaN. D1 as run 19: accession absent from both other tables AND no
    different-accession positive window of another biosample overlapping >= 50%; shared = accession in all 3."""
    pos = te.label_binary.values == 1
    flags = np.full(len(te), np.nan)
    other_pos = {}
    for b in others:
        db = pd.read_parquet(f"/input/win/{b}_gc_matched.parquet")
        pb = db[db.label_binary == 1]
        per_chrom = {}
        for c in pb.chrom.unique():
            selc = pb[pb.chrom == c]
            order = np.argsort(selc.start.values)
            per_chrom[c] = (selc.start.values[order], selc.accession.values[order])
        other_pos[b] = (set(pb.accession.values), per_chrom)
    for i in np.where(pos)[0]:
        row = te.iloc[i]
        acc = row.accession
        in_b = {b: acc in other_pos[b][0] for b in others}
        if all(in_b.values()):
            flags[i] = 0  # shared: in all three tables
            continue
        # D1: absent from both other tables AND no different-accession other-bio window with >= 50% overlap
        only = not any(in_b.values())
        clash = False
        if only:
            for b in others:
                starts, accs = other_pos[b][1].get(row.chrom, (np.array([]), np.array([])))
                lo = np.searchsorted(starts, row.start - 999, "left")
                hi = np.searchsorted(starts, row.start + 999, "right")
                for s2, a2 in zip(starts[lo:hi], accs[lo:hi]):
                    ov = min(s2 + 1000, row.end) - max(s2, row.start)
                    if ov >= 500 and a2 != acc:
                        clash = True
                        break
                if clash:
                    break
        flags[i] = 1 if (only and not clash) else -1
    return flags, pos


flags, pos_mask = d1_flags()
res["specificity"] = {
    "d1_rule": "run-19 D1: accession absent from both other biosample tables and no different-accession "
               "other-biosample positive window with >= 50% 1 kb overlap; shared = accession in all three",
    "n_positive_test": int(pos_mask.sum()),
    "n_specific": int((flags == 1).sum()), "n_shared_all3": int((flags == 0).sum()),
    "n_ambiguous": int((flags == -1).sum()),
}
# contrast restricted to biosample-specific windows: matched subset whose positives are D1-specific
sp_pos = (flags == 1)
sub = sp_pos | (~pos_mask)  # D1-specific positives + all negatives (the cCRE-vs-background task restricted)
subMK = np.zeros(len(te), dtype=bool)
if sub.sum() > 20:
    subMK = matched_mask(te.gc.values[sub].astype(np.float32), cpg_oe(list(te.sequence.values[sub])), yte[sub])
    msub = np.where(sub)[0][subMK]
    res["specificity"]["matched_subset_positives_specific"] = {
        "n": int(len(msub)), "n_pos": int(sp_pos[sub][subMK].sum()),
        "within_auc": fast_auc(yte[msub], pw[msub]), "best_cross_auc": fast_auc(yte[msub], pc[best_cross][msub]),
        "within_minus_bestcross": pair_ci(yte[sub], pc[best_cross][sub], pw[sub], subMK)}
else:
    res["specificity"]["matched_subset_positives_specific"] = {"n": int(sub.sum()), "note": "too few windows"}

# run-19 D1 task: D1-specific positives vs shared-all-3 positives, GC+CpG matched
d1 = (flags == 1) | (flags == 0)
if d1.sum() > 20:
    dy = (flags[d1] == 1).astype(np.int64)  # 1 = only-in-this-biosample, 0 = shared
    dgc = te.gc.values[d1].astype(np.float32)
    doe = cpg_oe(list(te.sequence.values[d1]))
    dMK = matched_mask(dgc, doe, dy)
    contrast = pw - np.maximum.reduce([pc[b] for b in others])
    res["specificity"]["d1_task_specific_vs_shared"] = {
        "n_pos": int(dy.sum()), "n_neg": int((1 - dy).sum()), "matched_n": int(dMK.sum()),
        "auc_within": fast_auc(dy[dMK], pw[d1][dMK]), "auc_best_cross": fast_auc(dy[dMK], pc[best_cross][d1][dMK]),
        "auc_contrast": fast_auc(dy[dMK], contrast[d1][dMK])}
    # R2: rank correlation between the per-window AG contrast and the D1 flag
    pos_idx = np.where(pos_mask)[0]
    f_ = flags[pos_idx].astype(float)
    keep_f = np.isfinite(f_)
    rho_all = float(spearmanr(contrast[pos_idx][keep_f], f_[keep_f]).statistic)
    mpos = pos_idx[keep_f][MK[pos_idx][keep_f]]
    rho_m = float(spearmanr(contrast[mpos], flags[mpos]).statistic)
    res["specificity"]["r2_spearman_contrast_vs_d1flag"] = {
        "all_positive_test": {"rho": rho_all, "n": int(keep_f.sum())},
        "matched_positive_test": {"rho": rho_m, "n": int(len(mpos))}}
else:
    res["specificity"]["d1_task_specific_vs_shared"] = {"n": int(d1.sum()), "note": "too few windows"}
    res["specificity"]["r2_spearman_contrast_vs_d1flag"] = None

res["variant_scoring"] = {"skipped": True,
                          "reason": "no dbSNP/rsID source available in-job (windows parquet has no rsIDs); "
                                    "plan fallback: skip (b) and record it"}
res_df["d1_flag"] = flags
res_df.to_csv(OUTFILE, index=False)
api.upload_file(path_or_fileobj=OUTFILE, path_in_repo=OUTFILE, repo_id=SCORES_REPO, repo_type="dataset",
                commit_message=f"exp48 cross-cell scores {OUTFILE}")
jdump(res, "res.json")
api.upload_file(path_or_fileobj="res.json", path_in_repo=f"{PFX}{bio}_agcrosscell.json",
                repo_id=RUNS_REPO, repo_type="dataset", commit_message=f"exp48 {bio} agcrosscell results")
print(json.dumps(res, indent=1), flush=True)
print("DONE", flush=True)
