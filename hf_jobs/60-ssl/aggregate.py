"""Experiment 60: offline aggregate (run AFTER all 27 exp60 result JSONs have landed).

The plan's R1/R2 compare arms on the same matched test windows, but each job trains one arm, so
the paired statistics are computed here. Downloads exp60_{bio}_{variant}_seed{n}.json for all
3 biosamples x {ssl, random, shuffled} x seeds {0,1,2} from PxALabs/irg-cim-runs.

Rules (docs/research/exp54_63_plans.md section 60):
  R1: SSL-trunk beats random-init at matched AUROC with a bootstrap-positive margin in >= 2 of 3
      biosamples. Operationalised: per (biosample, seed), paired window bootstrap (B=2000, rng 0)
      of delta = AUROC(ssl) - AUROC(random) on the matched test set; a biosample counts as
      bootstrap-positive if >= 2 of 3 seeds have the 2.5th percentile of delta above 0.
  R2: if the shuffled-pretrain control recovers most of the SSL gain, the pretraining is
      composition learning. Operationalised: per biosample, recovery fraction = median over seeds
      of (shuffled - random) / (ssl - random); "recovers most" = recovery >= 0.5 (a >= 0.8
      sensitivity row is also reported).

Usage: python aggregate.py            (writes exp60_aggregate.json, prints the verdict inputs)
"""
import json, os, sys
import numpy as np
from scipy.stats import rankdata
from huggingface_hub import hf_hub_download

RUNS_REPO = "PxALabs/irg-cim-runs"
BIOS = ["tcell", "k562", "gm12878"]
VARIANTS = ["ssl", "random", "shuffled"]
SEEDS = [0, 1, 2]
B = 2000


def fast_auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1; r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paired_bootstrap(y, pa, pb, rng_seed=0):
    """Delta = AUROC(pa) - AUROC(pb), percentile CI over window resamples."""
    brng = np.random.default_rng(rng_seed); n = len(y); gaps = []
    for _ in range(B):
        ix = brng.integers(0, n, n); yy = y[ix]
        if yy.min() == yy.max(): continue
        gaps.append(fast_auc(yy, pa[ix]) - fast_auc(yy, pb[ix]))
    gaps = np.array(gaps)
    return {"point": fast_auc(y, pa) - fast_auc(y, pb),
            "lo": float(np.percentile(gaps, 2.5)), "hi": float(np.percentile(gaps, 97.5))}


res = {"B": B, "per_seed": {}, "r1_biosample_positive": {}, "r2_recovery": {}}
for bio in BIOS:
    arms = {}
    for v in VARIANTS:
        arms[v] = {}
        for s in SEEDS:
            p = hf_hub_download(RUNS_REPO, f"exp60_{bio}_{v}_seed{s}.json", repo_type="dataset")
            arms[v][s] = json.load(open(p))
    for s in SEEDS:  # alignment check: identical matched windows across arms
        ref = arms["ssl"][s]["pred"]["start"]
        for v in ("random", "shuffled"):
            assert arms[v][s]["pred"]["start"] == ref, f"alignment mismatch {bio} {v} seed{s}"
            assert arms[v][s]["pred"]["y"] == arms["ssl"][s]["pred"]["y"]
    for s in SEEDS:
        y = np.array(arms["ssl"][s]["pred"]["y"])
        p_ssl = np.array(arms["ssl"][s]["pred"]["p"])
        p_rand = np.array(arms["random"][s]["pred"]["p"])
        p_shuf = np.array(arms["shuffled"][s]["pred"]["p"])
        d_rand = paired_bootstrap(y, p_ssl, p_rand)
        d_shuf = paired_bootstrap(y, p_ssl, p_shuf)
        res["per_seed"][f"{bio}_seed{s}"] = {
            "matched_auc": {"ssl": arms["ssl"][s]["matched_auc"], "random": arms["random"][s]["matched_auc"],
                            "shuffled": arms["shuffled"][s]["matched_auc"]},
            "ssl_minus_random": d_rand, "ssl_minus_shuffled": d_shuf}
    pos = sum(1 for s in SEEDS if res["per_seed"][f"{bio}_seed{s}"]["ssl_minus_random"]["lo"] > 0)
    res["r1_biosample_positive"][bio] = {"n_seeds_bootstrap_positive": pos, "positive": pos >= 2}
    gains = [arms["shuffled"][s]["matched_auc"] - arms["random"][s]["matched_auc"] for s in SEEDS]
    sslg = [arms["ssl"][s]["matched_auc"] - arms["random"][s]["matched_auc"] for s in SEEDS]
    rec = float(np.median([g / g_s for g, g_s in zip(gains, sslg)])) if all(abs(g_s) > 1e-12 for g_s in sslg) else None
    res["r2_recovery"][bio] = {"median_recovery_fraction": rec, "recovers_most_at_0.5": (rec is not None and rec >= 0.5),
                               "recovers_most_at_0.8": (rec is not None and rec >= 0.8)}

res["r1_verdict_inputs"] = {bio: res["r1_biosample_positive"][bio]["positive"] for bio in BIOS}
res["r1_rule"] = "SSL beats random with bootstrap-positive margin in >= 2 of 3 biosamples"
with open("exp60_aggregate.json", "w") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res, indent=1))
