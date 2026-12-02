# %% [markdown]
# # 21 - Shortcut-reliance score (SRS) and strictness curve (W2.2)
#
# Question: can a single number say how much of a model's AUROC on the benchmark is carried by sequence composition and repeat content
# rather than by something that survives matching? Definition, per model and biosample (test chromosomes chr19-22):
#   SRS = (AUROC_random - AUROC_matched) / (AUROC_random - 0.5)
# AUROC_random is the AUROC on the whole test set (the benchmark's negatives are already GC-matched at curation, so "random" means
# "no further matching"). AUROC_matched is the AUROC on a subset with equal positives and negatives in every joint quantile cell of the
# matching covariates (same procedure as notebooks 05/06/08). SRS = 0: matching costs nothing; SRS = 1: all signal above chance is gone.
# SRS is undefined when AUROC_random is close to 0.5; all models here are far from it (about 0.84-0.89 on the full set).
# No model is trained and no GPU is used: this analysis re-uses the per-window test predictions of the 75 saved models and the
# composition logistic regression `comp3_lr` written by notebook 13 (kernel output of irg-13-wave1-uncertainty).
#
# Sweep: matching covariates (GC, CpG obs/exp) = "gccpg"; plus repeat fraction = "gccpgrep"; plus mean Umap k24 mappability = "gccpgrepmap";
# each at 4, 8 and 16 quantile bins per covariate (cells 16 / 64 / 256 for two covariates, up to 65,536 for four). Fine bins get sparse: for every
# set we report matched pairs, the fraction of positives retained and the number of non-empty cells.
# Residual confounding = AUROC of the composition-only model `comp3_lr` (GC, CpG, repeat fraction; trained on the train split) on the same set;
# we also report the AUROC of each raw covariate. The strictness curve plots model AUROC against this residual confounding across the sweep.
# Independent control (NOT used in the SRS above): sets matched on mappability alone (8 bins) and on repeat fraction alone (8 bins).
# Mappability source: UCSC hg38 hoffmanMappability k24.Umap.MultiTrackMappability.bw (verified reachable with HTTP range requests, 2.03 GB, mean over
# each 1 kb window times the covered fraction). If it cannot be read inside the kernel, the mappability constraint and mappability control are dropped
# and the repeat-only set is the independent control; the run log and write-up say which happened.
# Uncertainty: 95% window bootstrap (500 resamples of the test windows, the matched subset being the resampled windows inside the fixed matched
# mask) for family-level (seed-ensemble) SRS; and for rank statistics, windows are resampled and the statistic recomputed over the 20 seed-level models.
# Matching seed variability: 5 matching seeds, SD reported. Models: xgb_wide, xgb_tuned, shallow_cnn, attn_cnn (5 seeds each = 20 models), comp3_lr as a
# composition-only reference (not ranked).
#
# PRECOMMITTED PASS/FAIL RULES (written before any run; refinement of W2.2 in docs/research/novelty_and_next_experiments.md)
#  PRIMARY SPEC = gccpg at 8 bins (8x8), as in notebooks 05/06/08/13.
#  V1 (validity of the strictness axis): the composition-only AUROC falls with strictness, resid(full) > resid(gccpg 8x8) > resid(gccpgrep 8x8) in all three
#      biosamples. If V1 fails, SRS is not interpretable as "less confounding" and R1/R2 are reported but not read as support.
#  R1 (rank stability): Kendall tau-b between biosamples of the ranking of the 20 models by matched AUROC (primary spec), for each of the 3 biosample
#      pairs, is at least 0.7. Pass only if all 3 pairs reach 0.7. Also reported: the same for SRS ranking, for random-set AUROC ranking
#      (reference), for the 4 family means, and bootstrap 95% intervals. n = 20 models in 4 families of 5 seeds, so the taus mostly measure whether
#      the family order is the same across biosamples; the write-up says so.
#  R2 (independent control): Spearman rho between SRS(primary spec) and SRS on the independent control set (SRS_ctrl = (AUROC_random - AUROC_ctrl)
#      / (AUROC_random - 0.5), control = mappability-matched, 8 bins; fallback repeat-matched if mappability is unavailable), across the 20 models,
#      is at least 0.7 in each of the 3 biosamples (and a window-bootstrap interval is reported). A fixed offset or a slope far from 1 is reported, not hidden.
#  Sparsity: a set with fewer than 1,000 matched pairs is flagged "sparse" and is not used for any pass/fail decision.
#  VERDICT: H1 (SRS is a usable protocol: V1 and R1 and R2 all pass) / H0 (otherwise). A partial outcome is reported with which rule failed. All numbers are
#  reported whatever the verdict; a null or negative result is the result.
# Caveats fixed in advance: the benchmark is annotation-defined (cCRE) and test-only on four chromosomes; "matching" removes only what is matched, so a
# low SRS is not proof of no shortcut, and mappability/repeat/GC/CpG are correlated, so the control is independent of the matching but not of the
# underlying sequence composition.

# %%
import glob, itertools, json, os, re, subprocess, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

warnings.filterwarnings("ignore")
T0 = time.time()
FORCE_SMOKE = False  # versions 1-2 were smoke runs (3,000 test windows per biosample, 20 bootstrap replicates); set to False for the full run
SMOKE = FORCE_SMOKE or os.environ.get("IRG_SMOKE") == "1"
B_BOOT = 20 if SMOKE else 500
BIOS = ["tcell", "k562", "gm12878"]
FAMS = ["xgb_wide", "xgb_tuned", "shallow_cnn", "attn_cnn"]
REF = "comp3_lr"
MATCH_SEEDS = [0, 1, 2, 3, 4]
MIN_PAIRS = 200 if SMOKE else 1000  # the precommitted threshold is 1,000 pairs; relaxed only in the 3,000-window smoke run
MAP_URL = "https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/k24.Umap.MultiTrackMappability.bw"
OUT = Path("/kaggle/working/results")
OUT.mkdir(parents=True, exist_ok=True)


def find_one(pattern):
    m = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert len(m) == 1, (pattern, m)
    return m[0]


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def srs(a_rand, a_match):
    return (a_rand - a_match) / (a_rand - 0.5)


def match(cols, y, nb, seed=0):
    """Equal positives and negatives in each joint quantile cell (notebook 08 procedure). Returns mask, cells_total, cells_used."""
    rng = np.random.default_rng(seed)
    bins = [np.digitize(c, np.quantile(c, np.linspace(0, 1, nb + 1)[1:-1])) for c in cols]
    cell = np.ravel_multi_index(bins, (nb,) * len(cols))
    keep = np.zeros(len(y), dtype=bool)
    used = 0
    for u in np.unique(cell):
        pi, ni = np.where((cell == u) & (y == 1))[0], np.where((cell == u) & (y == 0))[0]
        n = min(len(pi), len(ni))
        if n:
            used += 1
            keep[rng.choice(pi, n, replace=False)] = True
            keep[rng.choice(ni, n, replace=False)] = True
    return keep, nb ** len(cols), used


# %% [markdown]
# ## Data: notebook 13 per-window predictions, window coordinates, mappability

# %%
PRED = {}
for b in BIOS:
    P = pd.read_parquet(find_one(f"preds_{b}.parquet"))
    T = pd.read_parquet(find_one(f"{b}_gc_matched.parquet"), columns=["id", "start", "end"])
    P = P.merge(T, on="id", how="left", validate="1:1")
    assert P.start.notna().all(), b
    if SMOKE:
        P = P.sample(3000, random_state=0).reset_index(drop=True)
    PRED[b] = P
    print(b, len(P), "test windows, positives", int(P.y.sum()), "columns", len(P.columns))

MAP_OK, MAP_NOTE = False, ""
try:
    try:
        import pyBigWig
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyBigWig"], check=True)
        import pyBigWig
    try:
        bw = pyBigWig.open(MAP_URL)  # remote range requests (needs a libcurl build of pyBigWig)
        assert bw is not None
        MAP_MODE = "remote range requests"
    except Exception as ex_remote:
        print("remote open failed:", ex_remote, "- downloading the file inside the kernel to /tmp (not to the output folder)", flush=True)
        import requests

        with requests.get(MAP_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open("/tmp/k24.bw", "wb") as fh:
                for chunk in r.iter_content(1 << 22):
                    fh.write(chunk)
        print("downloaded", os.path.getsize("/tmp/k24.bw"), "bytes", flush=True)
        bw = pyBigWig.open("/tmp/k24.bw")
        assert bw is not None, "could not open the bigWig"
        MAP_MODE = "downloaded to /tmp inside the kernel"
    print("mappability mode:", MAP_MODE)
    chroms = bw.chroms()
    rows = []
    for b in BIOS:
        P = PRED[b]
        vals = np.full(len(P), np.nan)
        for i, (c, s, e) in enumerate(zip(P.chrom.values, P.start.values, P.end.values)):
            assert c in chroms, c
            m = bw.stats(c, int(s), int(e), type="mean")[0]
            cv = bw.stats(c, int(s), int(e), type="coverage")[0]
            vals[i] = (m or 0.0) * (cv or 0.0)
        P["map_k24"] = vals
        rows.append(pd.DataFrame({"biosample": b, "id": P.id.values, "map_k24": vals}))
        print(b, "mappability mean", round(float(np.nanmean(vals)), 3), "min", round(float(np.nanmin(vals)), 3), "windows <0.5:", int((vals < 0.5).sum()), flush=True)
        assert 0 < np.nanmean(vals) <= 1 and not np.isnan(vals).any()
    pd.concat(rows).to_csv(OUT / "mappability_k24.csv", index=False)
    MAP_OK = True
except Exception as ex:  # drop the mappability constraint and control, say so
    MAP_NOTE = f"mappability unavailable: {type(ex).__name__}: {ex}"
    print("DROPPING mappability:", MAP_NOTE, flush=True)

# %% [markdown]
# ## Sets: sweep of matching specifications and the independent controls

# %%
SPECS = {}
for nb in (4, 8, 16):
    SPECS[f"gccpg_{nb}"] = (["gc", "cpg_oe"], nb)
    SPECS[f"gccpgrep_{nb}"] = (["gc", "cpg_oe", "rep_frac"], nb)
    if MAP_OK:
        SPECS[f"gccpgrepmap_{nb}"] = (["gc", "cpg_oe", "rep_frac", "map_k24"], nb)
CTRLS = {"ctrl_rep8": (["rep_frac"], 8)}
if MAP_OK:
    CTRLS["ctrl_map8"] = (["map_k24"], 8)
CTRL_PRIMARY = "ctrl_map8" if MAP_OK else "ctrl_rep8"
PRIMARY = "gccpg_8"
ALL = {**SPECS, **CTRLS}
print("specs", list(SPECS), "controls", list(CTRLS), "primary control", CTRL_PRIMARY)

# %% [markdown]
# ## Per biosample: point estimates, matched-pair counts, bootstrap

# %%
rows_fam, rows_model, rows_sets, CURVE = [], [], [], []
BOOT_MODEL = {}
rng_boot = np.random.default_rng(2026)
for b in BIOS:
    P = PRED[b]
    y = P.y.values.astype(int)
    n = len(y)
    cov = {"gc": P.gc.values, "cpg_oe": P.cpg_oe.values, "rep_frac": P.rep_frac.values}
    if MAP_OK:
        cov["map_k24"] = P.map_k24.values
    fam_cols = {f: [c for c in P.columns if re.fullmatch(f + r"_s\d", c)] for f in FAMS}
    fam_cols[REF] = [REF]
    for f in FAMS:
        assert len(fam_cols[f]) == 5, (b, f, fam_cols[f])
    models = [c for f in FAMS for c in fam_cols[f]]
    E = {f: P[cols].mean(axis=1).values for f, cols in fam_cols.items()}
    SC = {c: P[c].values for c in models}
    masks, setinfo = {}, {}
    for name, (cols, nb) in ALL.items():
        ms = [match([cov[c] for c in cols], y, nb, seed=s) for s in MATCH_SEEDS]
        mk = ms[0][0]
        masks[name] = mk
        setinfo[name] = {"cells_total": ms[0][1], "cells_used": ms[0][2], "n_matched": int(mk.sum()), "n_pairs": int(mk.sum() // 2),
                         "pos_retained": float(mk[y == 1].sum() / (y == 1).sum()), "sparse": bool(mk.sum() // 2 < MIN_PAIRS), "seed_masks": [m[0] for m in ms]}
        rows_sets.append({"biosample": b, "set": name, **{k: v for k, v in setinfo[name].items() if k != "seed_masks"},
                          **{f"auc_{c}": float(fast_auc(y[mk], cov[c][mk])) for c in cov}})
    masks["full"] = np.ones(n, dtype=bool)
    names = list(ALL)
    bf = {(s, f): [] for s in names for f in E}
    br = {f: [] for f in E}
    bm_rand, bm_prim, bm_ctrl = [], [], []
    for _ in range(B_BOOT):
        j = rng_boot.integers(0, n, n)
        yj = y[j]
        for f in E:
            br[f].append(fast_auc(yj, E[f][j]))
        for s in names:
            idx = j[masks[s][j]]
            for f in E:
                bf[(s, f)].append(fast_auc(y[idx], E[f][idx]))
        ip, ic = j[masks[PRIMARY][j]], j[masks[CTRL_PRIMARY][j]]
        bm_rand.append([fast_auc(yj, SC[c][j]) for c in models])
        bm_prim.append([fast_auc(y[ip], SC[c][ip]) for c in models])
        bm_ctrl.append([fast_auc(y[ic], SC[c][ic]) for c in models])
    BOOT_MODEL[b] = {"models": models, "rand": np.array(bm_rand), "prim": np.array(bm_prim), "ctrl": np.array(bm_ctrl)}
    br = {f: np.array(v) for f, v in br.items()}
    bf = {k: np.array(v) for k, v in bf.items()}
    for s in names + ["full"]:
        mk = masks[s]
        for f in E:
            ar = float(fast_auc(y, E[f]))
            am = float(fast_auc(y[mk], E[f][mk]))
            if s == "full":
                row = {"srs": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "srs_matchseed_sd": 0.0}
                bam = br[f]
            else:
                bam = bf[(s, f)]
                bs = srs(br[f], bam)
                sds = [srs(ar, fast_auc(y[m], E[f][m])) for m in setinfo[s]["seed_masks"]]
                row = {"srs": float(srs(ar, am)), "ci_lo": float(np.nanpercentile(bs, 2.5)), "ci_hi": float(np.nanpercentile(bs, 97.5)), "srs_matchseed_sd": float(np.std(sds))}
            rows_fam.append({"biosample": b, "set": s, "family": f, "auroc_random": ar, "auroc_matched": am,
                             "auroc_matched_ci_lo": float(np.nanpercentile(bam, 2.5)), "auroc_matched_ci_hi": float(np.nanpercentile(bam, 97.5)),
                             "resid_comp3_auroc": float(fast_auc(y[mk], E[REF][mk])), "n_pairs": int(mk.sum() // 2) if s != "full" else int(min(y.sum(), (1 - y).sum())),
                             "sparse": setinfo[s]["sparse"] if s != "full" else False, **row})
    sw = ["full"] + [s for s in SPECS if not setinfo[s]["sparse"]]
    for f in FAMS:
        xs = np.array([fast_auc(y[masks[s]], E[REF][masks[s]]) for s in sw])
        ys = np.array([fast_auc(y[masks[s]], E[f][masks[s]]) for s in sw])
        b1, b0 = np.polyfit(xs, ys, 1)
        bx = np.stack([br[REF] if s == "full" else bf[(s, REF)] for s in sw], 1)
        by = np.stack([br[f] if s == "full" else bf[(s, f)] for s in sw], 1)
        ests = np.array([np.polyfit(bx[i], by[i], 1) for i in range(B_BOOT)])
        at = ests[:, 1] + 0.5 * ests[:, 0]
        CURVE.append({"biosample": b, "family": f, "n_sets": len(sw), "slope": float(b1), "auroc_at_resid_0.5": float(b0 + 0.5 * b1),
                      "slope_ci_lo": float(np.percentile(ests[:, 0], 2.5)), "slope_ci_hi": float(np.percentile(ests[:, 0], 97.5)),
                      "at_0.5_ci_lo": float(np.percentile(at, 2.5)), "at_0.5_ci_hi": float(np.percentile(at, 97.5)), "resid_range": f"{xs.min():.3f}-{xs.max():.3f}"})
    for s in names:
        mk = masks[s]
        for c in models:
            ar, am = float(fast_auc(y, SC[c])), float(fast_auc(y[mk], SC[c][mk]))
            rows_model.append({"biosample": b, "model": c, "family": c.rsplit("_s", 1)[0], "set": s, "auroc_random": ar, "auroc_matched": am, "srs": float(srs(ar, am))})
    print(f"[{time.time()-T0:.0f}s] {b}: n={n}, pairs", {s: setinfo[s]["n_pairs"] for s in names}, flush=True)

FAM, MOD, SETS, CUR = pd.DataFrame(rows_fam), pd.DataFrame(rows_model), pd.DataFrame(rows_sets), pd.DataFrame(CURVE)
FAM.to_csv(OUT / "srs_family.csv", index=False)
MOD.to_csv(OUT / "srs_models.csv", index=False)
SETS.to_csv(OUT / "matched_set_sizes.csv", index=False)
CUR.to_csv(OUT / "strictness_curve_fits.csv", index=False)

# %% [markdown]
# ## Rank stability (R1), independent control (R2), validity (V1)

# %%
PAIRS = list(itertools.combinations(BIOS, 2))


def vec(df, b, s, col):
    d = df[(df.biosample == b) & (df["set"] == s)].set_index("model")
    return d.loc[BOOT_MODEL[b]["models"], col].values


R1 = []
for s in SPECS:
    for col in ("auroc_matched", "srs", "auroc_random"):
        for a, c in PAIRS:
            R1.append({"set": s, "ranked_by": col, "pair": f"{a}-{c}", "tau": float(kendalltau(vec(MOD, a, s, col), vec(MOD, c, s, col))[0])})
R1 = pd.DataFrame(R1)
rows = []
for a, c in PAIRS:
    for col, key in (("auroc_matched", "prim"), ("auroc_random", "rand")):
        pt = float(kendalltau(vec(MOD, a, PRIMARY, col), vec(MOD, c, PRIMARY, col))[0])
        bt = [kendalltau(BOOT_MODEL[a][key][j], BOOT_MODEL[c][key][j])[0] for j in range(B_BOOT)]
        rows.append({"set": PRIMARY, "ranked_by": col, "pair": f"{a}-{c}", "tau": pt, "ci_lo": float(np.nanpercentile(bt, 2.5)), "ci_hi": float(np.nanpercentile(bt, 97.5))})
    pt = float(kendalltau(vec(MOD, a, PRIMARY, "srs"), vec(MOD, c, PRIMARY, "srs"))[0])
    bt = [kendalltau(srs(BOOT_MODEL[a]["rand"][j], BOOT_MODEL[a]["prim"][j]), srs(BOOT_MODEL[c]["rand"][j], BOOT_MODEL[c]["prim"][j]))[0] for j in range(B_BOOT)]
    rows.append({"set": PRIMARY, "ranked_by": "srs", "pair": f"{a}-{c}", "tau": pt, "ci_lo": float(np.nanpercentile(bt, 2.5)), "ci_hi": float(np.nanpercentile(bt, 97.5))})
R1P = pd.DataFrame(rows)
fam_mean = MOD[MOD["set"] == PRIMARY].groupby(["biosample", "family"])[["auroc_matched", "srs"]].mean().reset_index()
R1F = []
for col in ("auroc_matched", "srs"):
    for a, c in PAIRS:
        va = fam_mean[fam_mean.biosample == a].set_index("family").loc[FAMS, col].values
        vc = fam_mean[fam_mean.biosample == c].set_index("family").loc[FAMS, col].values
        R1F.append({"ranked_by": col, "pair": f"{a}-{c}", "tau_4_families": float(kendalltau(va, vc)[0])})
R1F = pd.DataFrame(R1F)
R2 = []
for ctrl in CTRLS:
    for s in SPECS:
        for b in BIOS:
            R2.append({"set": s, "control": ctrl, "biosample": b, "spearman": float(spearmanr(vec(MOD, b, s, "srs"), vec(MOD, b, ctrl, "srs"))[0]),
                       "mean_srs_set": float(vec(MOD, b, s, "srs").mean()), "mean_srs_control": float(vec(MOD, b, ctrl, "srs").mean())})
R2 = pd.DataFrame(R2)
rows = []
for b in BIOS:
    pt = float(spearmanr(vec(MOD, b, PRIMARY, "srs"), vec(MOD, b, CTRL_PRIMARY, "srs"))[0])
    B_ = BOOT_MODEL[b]
    bt = [spearmanr(srs(B_["rand"][j], B_["prim"][j]), srs(B_["rand"][j], B_["ctrl"][j]))[0] for j in range(B_BOOT)]
    slope, icpt = np.polyfit(vec(MOD, b, PRIMARY, "srs"), vec(MOD, b, CTRL_PRIMARY, "srs"), 1)
    rows.append({"biosample": b, "set": PRIMARY, "control": CTRL_PRIMARY, "spearman": pt, "ci_lo": float(np.nanpercentile(bt, 2.5)), "ci_hi": float(np.nanpercentile(bt, 97.5)),
                 "slope_ctrl_on_srs": float(slope), "intercept": float(icpt)})
R2P = pd.DataFrame(rows)
for nm, d in (("rank_stability_by_spec", R1), ("rank_stability_primary", R1P), ("rank_stability_families", R1F), ("control_agreement_by_spec", R2), ("control_agreement_primary", R2P)):
    d.to_csv(OUT / f"{nm}.csv", index=False)

fm = FAM.set_index(["biosample", "set", "family"])
V1_detail = {b: {s: float(fm.loc[(b, s, REF), "resid_comp3_auroc"]) for s in ("full", "gccpg_8", "gccpgrep_8")} for b in BIOS}
V1 = all(v["full"] > v["gccpg_8"] > v["gccpgrep_8"] for v in V1_detail.values())
prim_sparse = bool(SETS[SETS["set"].isin([PRIMARY, CTRL_PRIMARY])]["sparse"].any())
R1_pass = bool((R1P[R1P.ranked_by == "auroc_matched"].tau >= 0.7).all())
R2_pass = bool((R2P.spearman >= 0.7).all())
verdict = {"V1_pass": bool(V1), "V1_detail": V1_detail, "R1_pass": R1_pass, "R1_taus_matched_auroc": R1P[R1P.ranked_by == "auroc_matched"].set_index("pair").tau.to_dict(),
           "R2_pass": R2_pass, "R2_spearman": R2P.set_index("biosample").spearman.to_dict(), "primary_or_control_set_sparse": prim_sparse,
           "control_used": CTRL_PRIMARY, "mappability_available": MAP_OK, "mappability_note": MAP_NOTE,
           "H1_all_pass": bool(V1 and R1_pass and R2_pass and not prim_sparse), "smoke": SMOKE}
json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1)
print(json.dumps(verdict, indent=1))

# %% [markdown]
# ## Strictness curve: model AUROC against residual confounding

# %%
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
colors = {"xgb_wide": "#1f77b4", "xgb_tuned": "#7fb3de", "shallow_cnn": "#d62728", "attn_cnn": "#ff9896"}
for ax, b in zip(axes, BIOS):
    d = FAM[FAM.biosample == b]
    for f in FAMS:
        g = d[(d.family == f) & d["set"].isin(["full"] + list(SPECS))].sort_values("resid_comp3_auroc")
        ax.plot(g.resid_comp3_auroc, g.auroc_matched, "-", color=colors[f], lw=1, alpha=0.6)
        for _, r in g.iterrows():
            ax.plot(r.resid_comp3_auroc, r.auroc_matched, "x" if r["set"] == "full" else ("^" if r["sparse"] else "o"), color=colors[f], ms=5)
        ax.plot([], [], "o-", color=colors[f], label=f)
    ax.axvline(0.5, color="grey", ls=":")
    ax.set_title(b)
    ax.set_xlabel("composition-only AUROC (comp3_lr) on the same set")
    ax.set_ylabel("model AUROC on the set")
    ax.legend(fontsize=7)
fig.suptitle("Strictness curve: x = full set, o = matching sweep, triangle = sparse (< min pairs)" + (" [SMOKE]" if SMOKE else ""))
fig.tight_layout()
fig.savefig(OUT / "strictness_curve.png", dpi=110)

print(FAM[FAM["set"] == PRIMARY][["biosample", "family", "auroc_random", "auroc_matched", "srs", "ci_lo", "ci_hi", "n_pairs"]].round(4).to_string())
json.dump({"smoke": SMOKE, "bootstrap_B": B_BOOT, "matching_seeds": MATCH_SEEDS, "min_pairs": MIN_PAIRS, "mappability_source": MAP_URL if MAP_OK else None,
           "mappability_note": MAP_NOTE, "mappability_mode": globals().get("MAP_MODE"), "accelerator": "none (CPU)", "runtime_s": round(time.time() - T0)}, open(OUT / "protocol.json", "w"), indent=1)
print("done", round(time.time() - T0), "s")
