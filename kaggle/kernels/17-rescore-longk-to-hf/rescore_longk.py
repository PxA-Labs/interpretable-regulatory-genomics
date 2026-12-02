# %% [markdown]
# # 17 - Independent re-score of the 21 saved notebook-15 XGBoost models (private HF repo PxALabs/irg-xgboost-longk)
# Notebook 15 saved 21 models (3 biosamples x [k8 x 3 seeds, spaced x 3 seeds, k6_ctrl x 1 seed]) and a results table, but the model card says they were not
# re-scored after export. This kernel downloads the private repo from inside Kaggle, rebuilds the features from the v2.1 matched tables, re-scores every model
# and compares with what notebook 15 recorded. It is pure CPU (no accelerator). Needs a Kaggle Secret HF_TOKEN (write access); the token is never printed.
#
# What notebook 15 recorded (so what can be compared): longk_final.csv holds per-model VALIDATION AUROC only (auroc_val). Test AUROC was recorded only
# as aggregates: longk_ladder.csv, level "original", families xgb_k8 / xgb_spaced, sets full and gc_cpg_matched, seed-mean and seed-ensemble AUROC;
# longk_diagnostics.csv holds the k6_ctrl seed-0 full-test AUROC. We compare exactly those, plus per-model validation AUROC. Per-model test AUROC is
# reported as a new, uncompared number.
#
# PRECOMMITTED READING (written before any run):
#  H1 (models are as published): every model loads and every compared quantity (per-model val AUROC; seed-mean and ensemble test AUROC on the full and
#     GC+CpG-matched sets for k8 and spaced; k6_ctrl full test) reproduces with absolute difference < 5e-4 (threshold of tools/hf/verify_xgb_models.py),
#     all 21 models present, and the SHA-256 manifest matches the downloaded files.
#  H0 (mismatch): any compared quantity differs by >= 5e-4, any model/row is missing, or any hash differs.
#  DECISION RULE: only if H1 holds, the model-card sentence saying the models were not re-scored is replaced by a sentence stating the re-score and the
#  max abs difference; otherwise the card is left unchanged and the mismatch is reported. The report (verification/rescore_report.csv and .md) is
#  pushed to the repo in both cases. The max abs AUROC difference is always reported.
#  Limits: this checks that the stored models and tables are consistent with the v2.1 data and the feature code; it does not check the science. Same
#  feature code and matching procedure as notebook 15 (copied, not imported), so a shared bug would not be detected. Validation AUROC from XGBoost's
#  internal metric vs sklearn may differ by tie handling (expected << 5e-4).

# %%
import glob, hashlib, json, os, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from huggingface_hub import HfApi, snapshot_download
from kaggle_secrets import UserSecretsClient
from sklearn.metrics import roc_auc_score

T0 = time.time()
REPO = "PxALabs/irg-xgboost-longk"
TOL = 5e-4
BIOS = ["tcell", "k562", "gm12878"]
SEEDS = [0, 1, 2]
tok = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=tok)
local = Path(snapshot_download(REPO, repo_type="model", token=tok, local_dir="/kaggle/working/repo"))
m = glob.glob("/kaggle/input/**/tcell_gc_matched.parquet", recursive=True)
assert m, os.listdir("/kaggle/input")
DATA = Path(m[0]).parent
print("repo files:", sorted(str(p.relative_to(local)) for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts))

# %% [markdown]
# ## Feature code (copied from kaggle/kernels/15-longk-xgb) and integrity check

# %%
LUT = np.full(256, -1, dtype=np.int64)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i
MASKS = {"k8": [list(range(8))], "spaced": [[0, 1, 3, 4, 6, 7], [0, 1, 4, 6, 7, 8], [0, 2, 3, 5, 6, 8]], "k6_ctrl": [list(range(6))]}


def sparse_feats(seqs, masks):
    w = len(masks[0])
    width = 4**w
    ptr, ind, dat = [0], [], []
    for s in seqs:
        a = LUT[np.frombuffer(s.encode(), dtype=np.uint8)]
        cols, wts = [], []
        for mi, offs in enumerate(masks):
            span = offs[-1] + 1
            n = len(a) - span + 1
            idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
            for o in offs:
                seg = a[o : o + n]
                ok &= seg >= 0
                idx = idx * 4 + np.where(seg >= 0, seg, 0)
            u, c = np.unique(idx[ok], return_counts=True)
            cols.append(u + mi * width)
            wts.append(c / max(c.sum(), 1))
        cols, wts = np.concatenate(cols), np.concatenate(wts)
        ind.append(cols.astype(np.int32))
        dat.append(wts.astype(np.float32))
        ptr.append(ptr[-1] + len(cols))
    return sp.csr_matrix((np.concatenate(dat), np.concatenate(ind), np.array(ptr)), shape=(len(seqs), width * len(masks)))


def cpg_oe(seqs):
    out = np.zeros(len(seqs), dtype=np.float32)
    for i, s in enumerate(seqs):
        L = len(s)
        c, g, cg = s.count("C"), s.count("G"), s.count("CG")
        out[i] = (cg / L) / (max(c, 1) / L * max(g, 1) / L)
    return out


def matched_mask(cols, y, nb, seed=0):
    rng = np.random.default_rng(seed)
    bins = [np.digitize(c, np.quantile(c, np.linspace(0, 1, nb + 1)[1:-1])) for c in cols]
    cell = np.ravel_multi_index(bins, (nb,) * len(cols))
    keep = np.zeros(len(y), dtype=bool)
    for u in np.unique(cell):
        pi, ni = np.where((cell == u) & (y == 1))[0], np.where((cell == u) & (y == 0))[0]
        n = min(len(pi), len(ni))
        if n:
            keep[rng.choice(pi, n, replace=False)] = True
            keep[rng.choice(ni, n, replace=False)] = True
    return keep


man_path = local / "MANIFEST.sha256"
hash_bad = []
if man_path.exists():
    for line in man_path.read_text().splitlines():
        h, rel = line.split("  ", 1)
        p = local / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            hash_bad.append(rel)
else:
    hash_bad.append("MANIFEST.sha256 missing")
print("manifest mismatches:", hash_bad)
final = pd.read_csv(local / "results" / "longk_final.csv")
ladder = pd.read_csv(local / "results" / "longk_ladder.csv")
diag = pd.read_csv(local / "results" / "longk_diagnostics.csv")
assert len(final) == 21, len(final)

# %% [markdown]
# ## Re-score

# %%
rows, missing, test_rows = [], [], []
for b in BIOS:
    d = pd.read_parquet(DATA / f"{b}_gc_matched.parquet")
    seqs = d.sequence.tolist()
    y_all = d.label_binary.values.astype(int)
    va, te = [(d.split == s).values for s in ("val", "test")]
    arr = np.array(seqs, dtype=object)
    S_va, S_te = arr[va].tolist(), arr[te].tolist()
    yv, yt = y_all[va], y_all[te]
    gc = d.gc.values.astype(np.float64)
    sets = {"full": np.ones(te.sum(), dtype=bool), "gc_cpg_matched": matched_mask([gc[te], cpg_oe(S_te)], yt, 8)}
    print(f"[{time.time()-T0:.0f}s] {b}: val n={va.sum()} test n={te.sum()} matched n={sets['gc_cpg_matched'].sum()}", flush=True)
    for fname in ("k8", "spaced", "k6_ctrl"):
        Xv, Xt = sparse_feats(S_va, MASKS[fname]), sparse_feats(S_te, MASKS[fname])
        P = {}
        for seed in ([0] if fname == "k6_ctrl" else SEEDS):
            f = local / "models" / f"{b}_xgb_{fname}_s{seed}.ubj"
            if not f.exists():
                missing.append(f.name)
                continue
            clf = xgb.XGBClassifier()
            clf.load_model(str(f))
            clf.set_params(device="cpu")
            pv, pt = clf.predict_proba(Xv)[:, 1], clf.predict_proba(Xt)[:, 1]
            P[seed] = pt
            rec = final[(final.biosample == b) & (final.features == fname) & (final.seed == seed)]
            if not len(rec):
                missing.append(f"longk_final row {b}/{fname}/s{seed}")
            rows.append(dict(biosample=b, features=fname, seed=seed, check="val_auroc_per_model", set="val", rescored=roc_auc_score(yv, pv),
                             recorded=float(rec.auroc_val.iloc[0]) if len(rec) else np.nan))
            for sn, mk in sets.items():
                test_rows.append(dict(biosample=b, features=fname, seed=seed, set=sn, auroc_test_per_model=roc_auc_score(yt[mk], pt[mk])))
            print(f"[{time.time()-T0:.0f}s] {b} {fname} s{seed}: val {rows[-1]['rescored']:.5f} (recorded {rows[-1]['recorded']:.5f})", flush=True)
        if not P:
            continue
        fam = {"k8": "xgb_k8", "spaced": "xgb_spaced"}.get(fname)
        for sn, mk in sets.items():
            if fname == "k6_ctrl":
                if sn == "full":
                    r = diag[(diag.biosample == b) & (diag.check.str.startswith("sparse k6 control"))]
                    rows.append(dict(biosample=b, features=fname, seed=0, check="test_auroc_ctrl_seed0", set=sn, rescored=roc_auc_score(yt[mk], P[0][mk]),
                                     recorded=float(r.auroc_ctrl.iloc[0]) if len(r) else np.nan))
                continue
            r = ladder[(ladder.biosample == b) & (ladder.level == "original") & (ladder.family == fam) & (ladder.set == sn)]
            ens = np.mean([P[s] for s in SEEDS if s in P], axis=0)
            for chk, val, col in (("test_auroc_seed_mean", np.mean([roc_auc_score(yt[mk], P[s][mk]) for s in P]), "auroc_seed_mean"),
                                  ("test_auroc_ensemble", roc_auc_score(yt[mk], ens[mk]), "auroc_ensemble")):
                rows.append(dict(biosample=b, features=fname, seed=-1, check=chk, set=sn, rescored=val, recorded=float(r[col].iloc[0]) if len(r) else np.nan))
        del Xv, Xt

rep = pd.DataFrame(rows)
rep["diff"] = rep.rescored - rep.recorded
rep["abs_diff"] = rep["diff"].abs()
rep["ok"] = rep.abs_diff < TOL
n_models = int((rep.check == "val_auroc_per_model").sum())
max_abs = float(rep.abs_diff.max()) if rep.abs_diff.notna().any() else float("nan")
all_ok = bool(len(rep) and rep.ok.all() and not rep.abs_diff.isna().any() and n_models == 21 and not missing and not hash_bad)
print(rep.groupby("check").abs_diff.agg(["count", "max"]))
print("models scored", n_models, "missing", missing, "max abs diff", max_abs, "AGREES" if all_ok else "DISAGREES")

# %% [markdown]
# ## Report and (conditional) model-card edit

# %%
OUT = Path("/kaggle/working/verification")
OUT.mkdir(exist_ok=True)
rep.to_csv(OUT / "rescore_report.csv", index=False)
pd.DataFrame(test_rows).to_csv(OUT / "rescore_test_auroc_per_model.csv", index=False)
by = rep.groupby("check").abs_diff.agg(["count", "max"]).reset_index()
md = [f"# Re-score of `{REPO}` (notebook 17)", "",
      f"Models scored: {n_models} of 21. Missing: {missing or 'none'}. Manifest mismatches: {hash_bad or 'none'}.",
      f"Max absolute AUROC difference over all compared quantities: **{max_abs:.2e}** (tolerance {TOL:.0e}). Verdict: **{'agrees' if all_ok else 'DOES NOT agree'}**.", "",
      "Recorded values come from `results/longk_final.csv` (per-model validation AUROC), `results/longk_ladder.csv` (level original; seed-mean and ensemble test AUROC, full and GC+CpG-matched sets) and `results/longk_diagnostics.csv` (k6_ctrl seed 0, full test). Per-model test AUROC was never recorded, so those numbers are new and in `rescore_test_auroc_per_model.csv`.", "",
      "| check | n | max abs diff |", "|---|---|---|"] + [f"| {r.check} | {int(r['count'])} | {r['max']:.2e} |" for _, r in by.iterrows()]
(OUT / "rescore_report.md").write_text("\n".join(md) + "\n")
api.upload_folder(folder_path=str(OUT), path_in_repo="verification", repo_id=REPO, repo_type="model", commit_message="notebook 17 re-score report")
card_msg = "card unchanged"
if all_ok:
    card = local / "README.md"
    if card.exists():
        txt = card.read_text()
        pat = re.compile(r"[^.\n]*not\s+(?:been\s+)?re-?scored[^.\n]*\.", re.I)
        if pat.search(txt):
            new = (f"The 21 models were independently re-scored from this repository on the v2.1 matched tables (notebook 17); validation AUROC and seed-mean/ensemble "
                   f"test AUROC reproduce the recorded values (max absolute difference {max_abs:.1e}; see verification/rescore_report.md).")
            api.upload_file(path_or_fileobj=pat.sub(new, txt, count=1).encode(), path_in_repo="README.md", repo_id=REPO, repo_type="model", commit_message="model card: models re-scored (notebook 17)")
            card_msg = "card sentence replaced"
        else:
            card_msg = "card has no 'not re-scored' sentence matched; card unchanged"
    else:
        card_msg = "no README.md in repo; card unchanged"
print(card_msg, "| done", round(time.time() - T0), "s")
