# %% [markdown]
# # 20b - Matcher calibration, part 2: run the notebook-10 matcher on the filters of the planted-motif models (W1.3)
#
# CPU-only kernel. Inputs: the filter PFM counts, library and instance ("oracle") counts written by kernel 20 (planted-motif training), and the
# JASPAR 2024 CORE vertebrate NR matrices. The matching statistic, the shuffle null (200 column permutations per motif, pooled per motif-width bin),
# the p-value and the Benjamini-Hochberg step are copied unchanged from notebook 10 (`std_cols`, `offsets`, `best_scores`, `bh`, and the body of
# `match_one`); the only change is that the full q matrix is returned so that recovery of a specific planted motif can be read off.
#
# Hypotheses, definitions and the decision rule are in the header of notebook 20 and are repeated here so that this file is self-contained:
#  Family(m) = JASPAR motifs with matcher score >= 0.8 against planted motif m (includes m). Recovered at level q = some filter has q < level against
#  some member of Family(m). Recovery = fraction of (model, planted motif) pairs recovered, pooled over 3 seeds x 10 motifs.
#  Evaluated only on conditions whose mean CNN validation AUROC >= 0.60.
#  H1 (matcher sensitive): at RATE 20% / STRENGTH 1.0, recovery at q < 0.05 >= 50% AND null-model filter false-positive rate (any q < 0.05) <= 5%.
#  H0 (matcher insensitive; the 0.4% of notebook 10 is largely a method ceiling): that recovery < 20%.
#  Partial: otherwise. Secondary (no rule): recovery by level, rate and strength; oracle recovery (matcher on the sampled instances, no CNN);
#  off-target rate; filter-level significant fraction next to the 0.4% of notebook 10.
#  Oracle caveat: oracle PFMs are tested in small per-width batches, so their BH q values are less penalised than CNN filters (128 per model); the
#  oracle is a ceiling for the statistic, not a like-for-like q comparison.
# No pretrained language models.

# %%
import glob, json, os, time, warnings, zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
ROOT = os.environ.get("IRG_INPUT", "/kaggle/input")
OUT = Path(os.environ.get("IRG_OUT", "/kaggle/working/results"))
OUT.mkdir(parents=True, exist_ok=True)
K_SHUF = 3 if SMOKE else 200
MIN_WIN, PSEUDO = 30, 1.0
WIDTH_EDGES = [0, 8, 10, 12, 15, 20, 1000]
FAMILY_THR = 0.8
LEVELS = [0.01, 0.05, 0.10, 0.20]


def find(name):
    m = glob.glob(f"{ROOT}/**/{name}", recursive=True)
    assert m, f"{name} not found under {ROOT}"
    return m[0]


# %% [markdown]
# ## JASPAR and matcher (copied from notebook 10)

# %%
def read_meme(path):
    motifs, cur = [], None
    for line in open(path):
        if line.startswith("MOTIF"):
            parts = line.split()
            cur = {"id": parts[1], "name": " ".join(parts[2:]), "rows": []}
            motifs.append(cur)
        elif cur is not None and line.strip() and line[0] in " 0123456789." and not line.startswith("letter"):
            vals = line.split()
            if len(vals) == 4:
                cur["rows"].append([float(v) for v in vals])
    for m in motifs:
        P = np.array(m.pop("rows"))
        P = (P + 1e-3) / (P + 1e-3).sum(1, keepdims=True)
        m["P"] = P
    return motifs


JASPAR = read_meme(find("jaspar2024_core_vert_nr.meme"))
if SMOKE:
    JASPAR = JASPAR[:200]
JID = {m["id"]: i for i, m in enumerate(JASPAR)}
print(len(JASPAR), "motifs")


def pfm_to_prob(c):
    return (c + PSEUDO / 4) / (c.sum(-1, keepdims=True) + PSEUDO)


def info_content(P):
    return (2 + (P * np.log2(P)).sum(-1)).sum(-1)


def std_cols(P):
    v = P - P.mean(-1, keepdims=True)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-8, v / np.maximum(n, 1e-8), 0.0)


def offsets(k, w):
    mo = min(6, w, k)
    for o in range(-(w - mo), k - mo + 1):
        fs, ms = max(0, o), max(0, -o)
        n = min(k - fs, w - ms)
        if n >= mo:
            yield fs, ms, n


def best_scores(Vf, motif_Vs):
    """Vf (F,k,4) standardized filter columns; motif_Vs list of (w,4) standardized. Returns (F, M) best mean column PCC."""
    nf, k, _ = Vf.shape
    out = np.full((nf, len(motif_Vs)), -1.0, dtype=np.float32)
    cache = {}
    for j, Vm in enumerate(motif_Vs):
        w = len(Vm)
        offs = cache.setdefault(w, list(offsets(k, w)))
        for Vs in (Vm, Vm[::-1, ::-1]):  # reverse complement: reverse columns, A<->T, C<->G (standardisation is channel-permutation invariant)
            C = np.einsum("fka,wa->fkw", Vf, Vs)
            for fs, ms, n in offs:
                s = np.einsum("fnn->f", C[:, fs : fs + n, ms : ms + n]) / n
                np.maximum(out[:, j], s, out=out[:, j])
    return out


def bh(p):
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


MOTIF_V = [std_cols(m["P"]) for m in JASPAR]
MOTIF_W = np.array([len(m["P"]) for m in JASPAR])
WBIN = np.digitize(MOTIF_W, WIDTH_EDGES[1:-1])


def match_q(key, C, nwin):
    """Same procedure as notebook-10 match_one; returns (kept filter indices, q matrix (Fk, M), obs score matrix)."""
    rng = np.random.default_rng(zlib.crc32(str(key).encode()))
    keep = np.where(nwin >= MIN_WIN)[0]
    if len(keep) == 0:
        return keep, np.ones((0, len(JASPAR))), np.zeros((0, len(JASPAR)))
    P = pfm_to_prob(C[keep])
    Vf = std_cols(P)
    obs = best_scores(Vf, MOTIF_V)
    shuf_Vs, shuf_bin = [], []
    for j, Vm in enumerate(MOTIF_V):
        for _ in range(K_SHUF):
            shuf_Vs.append(Vm[rng.permutation(len(Vm))])
            shuf_bin.append(WBIN[j])
    nul = best_scores(Vf, shuf_Vs)
    shuf_bin = np.array(shuf_bin)
    pv = np.ones_like(obs, dtype=np.float64)
    for b in np.unique(WBIN):
        pool = np.sort(nul[:, shuf_bin == b].ravel())
        cols = np.where(WBIN == b)[0]
        ge = len(pool) - np.searchsorted(pool, obs[:, cols], side="left")
        pv[:, cols] = (1 + ge) / (1 + len(pool))
    q = bh(pv.ravel()).reshape(pv.shape)
    return keep, q, obs


# %% [markdown]
# ## Load kernel-20 output, build families

# %%
_z = np.load(find("filter_pfm_counts.npz"))
NPZ = {k: _z[k] for k in _z.files}  # plain dict: the lazy NpzFile handle cannot be pickled for joblib workers
_z.close()
META = json.load(open(find("models_meta.json")))
print(len(META), "models;", len(NPZ), "arrays")
if SMOKE:
    META = META[:2]

FAM = {}  # motif id -> boolean family mask over JASPAR


def family(mid):
    if mid not in FAM:
        P = JASPAR[JID[mid]]["P"]
        sc = best_scores(std_cols(P)[None], MOTIF_V)[0]
        FAM[mid] = sc >= FAMILY_THR
        FAM[mid][JID[mid]] = True
    return FAM[mid]


for m in META:
    for mid in m["library"]:
        family(mid)
print("family sizes (median)", int(np.median([v.sum() for v in FAM.values()])) if FAM else 0)


def run_model(m):
    key = m["key"]
    keep, q, obs = match_q(key, NPZ[key + "__counts"], NPZ[key + "__nwin"])
    rows = []
    for mid in m["library"]:
        fm = family(mid)
        j = JID[mid]
        rows.append({"key": key, "condition": m["condition"], "rate": m["rate"], "strength": m["strength"], "seed": m["seed"], "val_auroc": m["val_auroc"],
                     "motif_id": mid, "motif_name": JASPAR[j]["name"], "family_size": int(fm.sum()), "n_filters": len(keep),
                     "min_q_family": float(q[:, fm].min()) if len(keep) else 1.0, "min_q_exact": float(q[:, j].min()) if len(keep) else 1.0,
                     "best_score_family": float(obs[:, fm].max()) if len(keep) else np.nan})
    allfam = np.zeros(len(JASPAR), bool)
    for mid in m["library"]:
        allfam |= family(mid)
    sig = (q < 0.05) if len(keep) else np.zeros((0, len(JASPAR)), bool)
    sig01 = (q < 0.01) if len(keep) else np.zeros((0, len(JASPAR)), bool)
    f = {"key": key, "condition": m["condition"], "rate": m["rate"], "strength": m["strength"], "seed": m["seed"], "val_auroc": m["val_auroc"],
         "n_filters": len(keep), "filters_q05": int(sig.any(1).sum()) if len(keep) else 0, "filters_q01": int(sig01.any(1).sum()) if len(keep) else 0,
         "filters_q05_offtarget": int((sig.any(1) & ~(sig & allfam[None]).any(1)).sum()) if len(keep) else 0,
         "filters_q05_in_family": int((sig & allfam[None]).any(1).sum()) if len(keep) else 0}
    return rows, f


res = Parallel(n_jobs=-1)(delayed(run_model)(m) for m in META)
REC = pd.DataFrame([r for rr, _ in res for r in rr])
FLT = pd.DataFrame([f for _, f in res])
REC.to_csv(OUT / "recovery_per_motif.csv", index=False)
FLT.to_csv(OUT / "filter_level.csv", index=False)
print(f"[{time.time()-T0:.0f}s] CNN-filter matching done")


# %% [markdown]
# ## Oracle: the matcher applied to the sampled planted instances themselves (no CNN), rate 20% models only

# %%
orc = []
for m in META:
    if m["rate"] != 0.20:
        continue
    for mid in m["library"]:
        orc.append((m, mid, NPZ[f"{m['key']}__oracle__{mid}"]))
by_w = {}
for m, mid, C in orc:
    by_w.setdefault(len(C), []).append((m, mid, C))


def run_oracle(w, items):
    C = np.stack([c for _, _, c in items])
    nwin = C.sum(-1)[:, 0]
    keep, q, obs = match_q(("oracle", w), C, nwin)
    rows = []
    for fi, i in enumerate(keep):
        m, mid, _ = items[i]
        fm = family(mid)
        rows.append({"key": m["key"], "condition": m["condition"], "strength": m["strength"], "seed": m["seed"], "motif_id": mid, "width": w,
                     "n_instances": int(nwin[i]), "min_q_family": float(q[fi, fm].min()), "min_q_exact": float(q[fi, JID[mid]])})
    return rows


ores = Parallel(n_jobs=-1)(delayed(run_oracle)(w, it) for w, it in by_w.items())
ORC = pd.DataFrame([r for rr in ores for r in rr])
ORC.to_csv(OUT / "oracle_recovery.csv", index=False)
print(f"[{time.time()-T0:.0f}s] oracle done")

# %% [markdown]
# ## Summaries and the precommitted rule

# %%
pd.set_option("display.width", 220, "display.max_columns", 30)
rows = []
for cond, g in REC.groupby("condition"):
    r = {"condition": cond, "rate": g.rate.iloc[0], "strength": g.strength.iloc[0], "n_pairs": len(g), "mean_val_auroc": g.groupby("key").val_auroc.first().mean()}
    for lv in LEVELS:
        r[f"recovery_family_q{lv}"] = float((g.min_q_family < lv).mean())
        r[f"recovery_exact_q{lv}"] = float((g.min_q_exact < lv).mean())
    rows.append(r)
SUM = pd.DataFrame(rows).sort_values(["rate", "strength"])
SUM.to_csv(OUT / "recovery_summary.csv", index=False)
FS = FLT.groupby("condition").agg(n_models=("key", "count"), mean_val_auroc=("val_auroc", "mean"), filters=("n_filters", "sum"), filters_q05=("filters_q05", "sum"),
                                  filters_q01=("filters_q01", "sum"), in_family=("filters_q05_in_family", "sum"), off_target=("filters_q05_offtarget", "sum"))
FS["frac_q05"] = FS.filters_q05 / FS.filters.clip(lower=1)
FS.to_csv(OUT / "filter_level_summary.csv")
OS = ORC.groupby(["strength"]).agg(n=("key", "count"), rec_family_q05=("min_q_family", lambda s: float((s < 0.05).mean())), rec_exact_q05=("min_q_exact", lambda s: float((s < 0.05).mean()))) if len(ORC) else pd.DataFrame()
OS.to_csv(OUT / "oracle_summary.csv")
print(SUM.round(3).to_string(index=False))
print(FS.round(3).to_string())
print(OS.round(3).to_string())

strong = SUM[(SUM.rate == 0.20) & (SUM.strength == 1.0)]
null = FS.loc["null"] if "null" in FS.index else None
verdict = "not evaluable (condition missing)"
if len(strong):
    s = strong.iloc[0]
    fp = float(null.frac_q05) if null is not None else float("nan")
    if s.mean_val_auroc < 0.60:
        verdict = f"CNN did not learn (mean val AUROC {s.mean_val_auroc:.3f} < 0.60); rule not evaluable"
    elif s["recovery_family_q0.05"] >= 0.5 and fp <= 0.05:
        verdict = "H1"
    elif s["recovery_family_q0.05"] < 0.2:
        verdict = "H0"
    else:
        verdict = "partial"
    print(f"RULE: recovery(20%,1.0,q<0.05)={s['recovery_family_q0.05']:.3f}, null filter FP={fp:.4f} -> {verdict}")
(OUT / "protocol.json").write_text(json.dumps({"k_shuffles": K_SHUF, "min_windows": MIN_WIN, "pseudocount": PSEUDO, "width_edges": WIDTH_EDGES, "family_threshold": FAMILY_THR,
                                               "levels": LEVELS, "n_motifs": len(JASPAR), "n_models": len(META), "smoke": SMOKE, "verdict": verdict,
                                               "runtime_s": round(time.time() - T0)}, indent=1))
print(f"done in {time.time()-T0:.0f}s")
