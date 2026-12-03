# %% [markdown]
# # 20 - Can our filter-to-JASPAR matcher recover motifs that we know are there? (W1.3, calibration of notebook 10)
#
# Notebook 10 found that 16 of 3,699 first-layer CNN filters (0.4%) match a JASPAR 2024 motif at BH q < 0.05. That number mixes two things: what the
# models learned, and what the matcher can detect. This experiment measures the second one. Known JASPAR motifs are planted into real
# GC/CpG-matched background windows, a ShallowCNN (notebook-07 definition) is trained to detect the planted windows, and the IDENTICAL matcher of
# notebook 10 is run on its first-layer filters. This kernel (GPU, short) builds the data, trains and extracts the filter PFMs; kernel 20b (CPU) runs
# the matcher and the analysis.
#
# DESIGN (cheaper valid design, chosen before any run)
#  * Synthetic detection task on real backgrounds: negatives are label-0 windows of the GC-matched T-cell table (train/val splits only; test
#    chromosomes unused). A random half of them receives planted motifs and gets label 1, the other half is left untouched. Both halves are random
#    draws from the SAME GC/CpG-matched pool, so composition is matched by construction (the residual composition difference from the inserts is
#    measured and reported). Real cCRE labels are NOT used: real labels contain unknown real motifs and would confound recovery.
#  * Alternative rejected: planting into the real-label task (positives and negatives of notebook 07) and re-training. It costs the same but cannot say
#    which filters are "false positives", because the real signal is unknown. Tomtom was not run: no verified offline MEME suite; comparison with an
#    established matcher is NOT part of this experiment.
#  * Library: 10 JASPAR 2024 CORE vertebrate NR motifs (width 8-16), drawn per seed, greedily chosen so that no two library motifs have mutual matcher
#    score >= 0.6. Each motif is planted INDEPENDENTLY in a positive window with probability RATE (so a window can carry several), at a random
#    non-overlapping position and random strand, with instance bases sampled from the motif probabilities raised to STRENGTH and renormalised
#    (STRENGTH 1.0 = the JASPAR matrix itself; 0.5 = a flattened, weaker version).
#  * Grid: RATE in {1%, 5%, 20%} x STRENGTH in {1.0, 0.5}, plus a NULL condition (RATE 0: labels independent of sequence), 3 seeds (0-2) = 21 models.
#  * Model: ShallowCNN(128 filters, k=15), Adam 1e-3, batch 256, up to 25 epochs, patience 4 on validation AUROC (best-validation weights kept).
#    20,000 train windows (50% planted), 6,000 validation windows. Filter PFMs from the validation windows exactly as in notebook 10
#    (activation > 0.7 x filter max, filters with >= 30 windows kept).
#  * Also saved: counts of the sampled instances (an "oracle" PFM per planted motif, no CNN involved) so that kernel 20b can separate the
#    matcher's own ceiling from whether the CNN learned the motif.
#
# DEFINITIONS (used by kernel 20b). Family(m) = JASPAR motifs whose matcher score against planted motif m is >= 0.8 (includes m). A planted motif
#  is RECOVERED at level q if some filter of that model has q < level against some motif in Family(m). Recovery = fraction of (model, planted
#  motif) pairs recovered, pooled over 3 seeds x 10 motifs. FALSE-POSITIVE rate = fraction of filters (>= 30 windows) of the NULL models with any
#  q < 0.05; off-target rate = fraction of significant filters of planted models whose significant motifs lie wholly outside every Family.
#
# PRECOMMITTED READING (written before any run). The rule is evaluated only on conditions where the CNN demonstrably learned the task
#  (mean validation AUROC >= 0.60); conditions where it did not are reported as "CNN did not learn", not as matcher failures.
#  H1 (the matcher is sensitive; the 0.4% is informative about the models): at RATE 20% / STRENGTH 1.0, recovery at q < 0.05 is >= 50% AND the
#     null-model filter FP rate is <= 5%.
#  H0 (the matcher is insensitive; the 0.4% is mostly a method ceiling): at RATE 20% / STRENGTH 1.0, recovery at q < 0.05 is < 20%.
#  Partial otherwise (20% to 50%, or FP rate > 5%): reported with the numbers; no verdict about notebook 10 beyond "weakly sensitive".
#  Secondary, no rule: recovery vs q level (0.01, 0.05, 0.1, 0.2) and vs RATE and STRENGTH (detection threshold); oracle recovery (matcher on the
#  sampled instances, no CNN) as the matcher's own ceiling; filter-level significant fraction in planted models next to the 0.4% of notebook 10.
#  What the result cannot show: that real regulatory motifs are planted like this (independent, fixed-strength, uniform position, one motif class
#  per window); that a different architecture or real labels behave the same; that Tomtom would do better or worse; anything about which real
#  motifs the notebook-07 models use. A pass says "the matcher can see easy planted motifs", not "the notebook-07 filters contain none".
# Not run (budget/scope): attention CNN, per-base attribution AUPRC, an established matcher, rates below 1%, positional/grammar effects.
# No pretrained language models.

# %%
import glob, json, os, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
T0 = time.time()
SMOKE = os.environ.get("IRG_SMOKE") == "1"
ROOT = os.environ.get("IRG_INPUT", "/kaggle/input")
OUT = Path(os.environ.get("IRG_OUT", "/kaggle/working/results"))
OUT.mkdir(parents=True, exist_ok=True)
N_TR, N_VA = (1000, 600) if SMOKE else (20000, 6000)
MAX_EP, PAT = (2, 2) if SMOKE else (25, 4)
SEEDS = [0] if SMOKE else [0, 1, 2]
RATES = [0.20] if SMOKE else [0.01, 0.05, 0.20]
STRENGTHS = [1.0] if SMOKE else [1.0, 0.5]
N_LIB, THR_FRAC, MIN_WIN = 10, 0.7, 30
LIB_MAX_SIM = 0.6
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def find(name):
    m = glob.glob(f"{ROOT}/**/{name}", recursive=True)
    assert m, f"{name} not found under {ROOT}"
    return m[0]


DATA = Path(find("tcell_gc_matched.parquet")).parent
print("device", DEV, "smoke", SMOKE, "data", DATA)


# %% [markdown]
# ## JASPAR and the matcher score (copied from notebook 10; used here only to keep library motifs dissimilar)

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


def std_cols(P):
    v = P - P.mean(-1, keepdims=True)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-8, v / np.maximum(n, 1e-8), 0.0)


def pair_score(Pa, Pb):
    """Best mean column PCC over both strands and offsets (overlap >= min(6, widths)); same statistic as notebook 10."""
    A, B = std_cols(Pa), std_cols(Pb)
    best = -1.0
    for Bs in (B, B[::-1, ::-1]):
        mo = min(6, len(A), len(Bs))
        for o in range(-(len(Bs) - mo), len(A) - mo + 1):
            fs, ms = max(0, o), max(0, -o)
            n = min(len(A) - fs, len(Bs) - ms)
            if n >= mo:
                best = max(best, float((A[fs : fs + n] * Bs[ms : ms + n]).sum(-1).mean()))
    return best


JASPAR = read_meme(find("jaspar2024_core_vert_nr.meme"))
if SMOKE:
    JASPAR = JASPAR[:200]
CAND = [i for i, m in enumerate(JASPAR) if 8 <= len(m["P"]) <= 16]
print(len(JASPAR), "motifs;", len(CAND), "candidates for the planting library (width 8-16)")


def draw_library(seed):
    rng = np.random.default_rng(1000 + seed)
    order = rng.permutation(CAND)
    lib = []
    for i in order:
        if all(pair_score(JASPAR[i]["P"], JASPAR[j]["P"]) < LIB_MAX_SIM for j in lib):
            lib.append(int(i))
        if len(lib) == N_LIB:
            break
    assert len(lib) == N_LIB, "could not draw a dissimilar library"
    return lib


# %% [markdown]
# ## Background windows and planting

# %%
ENC = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    ENC[ord(c)] = i
COMP = str.maketrans("ACGT", "TGCA")

d = pd.read_parquet(DATA / "tcell_gc_matched.parquet", columns=["sequence", "label_binary", "split"])
d = d[(d.label_binary == 0) & d.split.isin(["train", "val"])]
d = d[d.sequence.str.len() == d.sequence.str.len().mode()[0]]
d = d[~d.sequence.str.contains("N")]
L = int(d.sequence.str.len().iloc[0])
POOL = {s: d[d.split == s].sequence.tolist() for s in ("train", "val")}
print("window length", L, "pool sizes", {k: len(v) for k, v in POOL.items()})
assert len(POOL["train"]) >= N_TR and len(POOL["val"]) >= N_VA, "pool too small: lower N_TR/N_VA and document it"


def sample_instance(P, strength, rng):
    Q = P**strength
    Q = Q / Q.sum(1, keepdims=True)
    return "".join("ACGT"[rng.choice(4, p=q)] for q in Q)


def plant(seq, lib, rate, strength, rng, inst_counts):
    s = list(seq)
    taken = np.zeros(len(s), bool)
    for j in lib:
        if rng.random() >= rate:
            continue
        P = JASPAR[j]["P"]
        w = len(P)
        inst = sample_instance(P, strength, rng)  # drawn in the motif's own orientation
        for _ in range(20):
            pos = int(rng.integers(0, len(s) - w + 1))
            if not taken[pos : pos + w].any():
                break
        else:
            continue
        inst_counts[j][np.arange(w), ["ACGT".index(c) for c in inst]] += 1
        ins = inst.translate(COMP)[::-1] if rng.random() < 0.5 else inst  # random strand
        s[pos : pos + w] = list(ins)
        taken[pos : pos + w] = True
    return "".join(s)


def build_split(pool_seqs, n, lib, rate, strength, rng):
    idx = rng.permutation(len(pool_seqs))[:n]
    seqs = [pool_seqs[i] for i in idx]
    y = np.zeros(n, int)
    y[rng.permutation(n)[: n // 2]] = 1
    counts = {j: np.zeros((len(JASPAR[j]["P"]), 4)) for j in (lib or [])}
    out = [plant(s, lib, rate, strength, rng, counts) if (yy == 1 and lib) else s for s, yy in zip(seqs, y)]
    return out, y, counts


def to_idx(seqs):
    return torch.from_numpy(np.stack([ENC[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])).long()


def onehot(idx):
    return F.one_hot(idx.clamp(max=4), 5)[..., :4].float().permute(0, 2, 1)


def comp_stats(seqs, y):
    gc = np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs])
    cpg = np.array([s.count("CG") / max(1.0, s.count("C") * s.count("G") / len(s)) for s in seqs])
    return {"gc_pos": float(gc[y == 1].mean()), "gc_neg": float(gc[y == 0].mean()), "cpg_oe_pos": float(cpg[y == 1].mean()), "cpg_oe_neg": float(cpg[y == 0].mean())}


# %% [markdown]
# ## Model (notebook-07 ShallowCNN), training, and filter PFMs (notebook-10 definition)

# %%
class ShallowCNN(nn.Module):
    def __init__(self, n_filters=128, k=15):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k, padding=k // 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        return self.fc(self.drop(F.relu(self.conv(x)).amax(-1))).squeeze(-1)


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    return torch.cat([model(onehot(X[i : i + bs].to(DEV))).cpu() for i in range(0, len(X), bs)]).numpy()


@torch.no_grad()
def filter_pfms(conv, X, bs=256):
    k, nf = conv.kernel_size[0], conv.out_channels
    mx = torch.zeros(nf, device=DEV)
    for i in range(0, len(X), bs):
        mx = torch.maximum(mx, F.relu(conv(onehot(X[i : i + bs].to(DEV)))).amax((0, 2)))
    thr = THR_FRAC * mx
    counts = torch.zeros(nf, 4, k, device=DEV)
    nwin = torch.zeros(nf, device=DEV)
    for i in range(0, len(X), bs):
        oh = onehot(X[i : i + bs].to(DEV))
        mask = ((F.relu(conv(oh)) > thr[None, :, None]) & (mx > 0)[None, :, None]).float()
        win = F.pad(oh, (k // 2, k // 2)).unfold(2, k, 1)
        counts += torch.einsum("bfl,bclk->fck", mask, win)
        nwin += mask.sum((0, 2))
    return counts.permute(0, 2, 1).cpu().numpy(), nwin.cpu().numpy()


def train(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    model = ShallowCNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    yt = torch.from_numpy(ytr).float()
    best, best_state, bad = -1.0, None, 0
    for ep in range(MAX_EP):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 256):
            b = perm[i : i + 256]
            loss = F.binary_cross_entropy_with_logits(model(onehot(Xtr[b].to(DEV))), yt[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        auc = roc_auc_score(yva, predict(model, Xva))
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PAT:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1


# %%
conds = [("null", 0.0, 1.0)] + [(f"r{int(r*100)}_s{s}", r, s) for r in RATES for s in STRENGTHS]
PF, META = {}, []
for seed in SEEDS:
    lib = draw_library(seed)
    for name, rate, strength in conds:
        rng = np.random.default_rng(10_000 * (seed + 1) + int(rate * 1000) + int(strength * 10))
        use_lib = lib if rate > 0 else None
        tr, ytr, ctr = build_split(POOL["train"], N_TR, use_lib, rate, strength, rng)
        va, yva, _ = build_split(POOL["val"], N_VA, use_lib, rate, strength, rng)
        Xtr, Xva = to_idx(tr), to_idx(va)
        model, auc, nep = train(Xtr, ytr, Xva, yva, seed)
        key = f"{name}__s{seed}"
        c, n = filter_pfms(model.conv, Xva)
        PF[key + "__counts"], PF[key + "__nwin"] = c, n
        for j in (use_lib or []):
            PF[f"{key}__oracle__{JASPAR[j]['id']}"] = ctr[j]
        META.append({"key": key, "condition": name, "rate": rate, "strength": strength, "seed": seed, "val_auroc": float(auc), "epochs_run": nep,
                     "library": [JASPAR[j]["id"] for j in (use_lib or [])],
                     "n_instances_train": {JASPAR[j]["id"]: int(ctr[j][0].sum()) for j in (use_lib or [])},
                     "n_filters_ge_min_windows": int((n >= MIN_WIN).sum()), **comp_stats(va, yva)})
        print(f"[{time.time()-T0:.0f}s] {key}: val AUROC {auc:.3f} epochs {nep} filters>=30 windows {(n >= MIN_WIN).sum()}", flush=True)

np.savez_compressed(OUT / "filter_pfm_counts.npz", **PF)
(OUT / "models_meta.json").write_text(json.dumps(META, indent=1))
pd.DataFrame(META).drop(columns=["library", "n_instances_train"]).to_csv(OUT / "models_summary.csv", index=False)
(OUT / "protocol.json").write_text(json.dumps({"n_train": N_TR, "n_val": N_VA, "window_length": L, "rates": RATES, "strengths": STRENGTHS, "seeds": SEEDS,
                                               "n_lib": N_LIB, "lib_max_sim": LIB_MAX_SIM, "thr_frac": THR_FRAC, "min_windows": MIN_WIN, "max_epochs": MAX_EP,
                                               "patience": PAT, "smoke": SMOKE, "device": DEV, "torch": torch.__version__,
                                               "runtime_s": round(time.time() - T0)}, indent=1))
pd.set_option("display.width", 200)
print(pd.DataFrame(META).drop(columns=["library", "n_instances_train"]).round(3).to_string(index=False))
print(f"done in {time.time()-T0:.0f}s")
