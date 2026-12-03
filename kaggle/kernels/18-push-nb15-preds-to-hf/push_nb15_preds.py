# %% [markdown]
# # 18 - publish the notebook-15 per-window predictions to the run archive on Hugging Face, from inside Kaggle (no local download)
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook; the token is read from the secret and never printed.
#
# **Purpose (housekeeping, not an experiment).** The run archive `PxALabs/irg-experiment-runs` states in its card that the run 15 per-window predictions
# (`longk_preds_<biosample>.parquet`) exist only in the Kaggle output of kernel `irg-15-longk-xgb`. This notebook copies them, unmodified, to
# `runs/20261120_irg-15-longk-xgb/results/`, adds their SHA-256 lines to the repository `MANIFEST.sha256`, and updates the three card passages that
# become outdated. Licence and `viewer: false` in the card front matter are left untouched; no repository is created and none is made public.
#
# **Precommitted hypotheses (about the operation, not about science).**
# * H1: exactly 3 parquet files are found in the attached kernel output, every card passage to be replaced is found verbatim, the card front matter is unchanged,
#   and after the upload each file downloaded back from the Hub has the same SHA-256 as the local copy and appears in the new manifest.
# * H0: any of these checks fails.
#
# **Decision rule.** The result counts as published only if every assertion passes and the final printout reports `H1`. All checks on local staging data run
# before anything is sent; the Hub receives a single commit, so a failed pre-check leaves the repository untouched. A failed post-upload check is reported as H0 and the commit is inspected by the owner.

# %%
import hashlib, glob, re
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-experiment-runs"
DEST = "runs/20261120_irg-15-longk-xgb/results"
BIOS = ["tcell", "k562", "gm12878"]
api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# %% [markdown]
# ## 1. Locate the predictions and read the current card and manifest

# %%
found = sorted(glob.glob("/kaggle/input/**/longk_preds_*.parquet", recursive=True))
print(found)
names = sorted(Path(p).name for p in found)
assert names == sorted(f"longk_preds_{b}.parquet" for b in BIOS), names
local = {Path(p).name: p for p in found}
local_sha = {n: sha(p) for n, p in local.items()}
added_mb = sum(Path(p).stat().st_size for p in local.values()) / 1e6
print(local_sha, f"{added_mb:.2f} MB")

card_path = hf_hub_download(REPO, "README.md", repo_type="dataset", token=api.token)
man_path = hf_hub_download(REPO, "MANIFEST.sha256", repo_type="dataset", token=api.token)
card = open(card_path, encoding="utf-8").read()
manifest = open(man_path, encoding="utf-8").read()
front = card.split("---", 2)[1]

# %% [markdown]
# ## 2. Edit the card (exact replacements, each must match once) and the manifest

# %%
def replace_once(text, old, new):
    assert text.count(old) == 1, f"expected exactly one match for: {old[:60]!r}"
    return text.replace(old, new)


new_card = card
m = re.search(r"(\d+) Parquet", new_card)
assert m, "Parquet count not found"
new_card = replace_once(new_card, m.group(0), f"{int(m.group(1)) + 3} Parquet")
new_card = replace_once(new_card, "16 MB in total", f"16 MB in total before adding the run 15 prediction files ({added_mb:.1f} MB)")
old_note = "- Run 15 per-window predictions (`longk_preds_<biosample>.parquet`) are only in the Kaggle kernel output, not in this dataset.\n"
new_card = replace_once(new_card, old_note, "")
anchor = "- `runs/20261120_irg-14-shuffle-ladder/results/ladder_preds_<biosample>.parquet`: per-level ensemble predictions on shuffled test windows.\n"
new_card = replace_once(new_card, anchor, anchor + "- `runs/20261120_irg-15-longk-xgb/results/longk_preds_<biosample>.parquet`: per-window test predictions of the run 15 XGBoost models (8-mer, spaced, 6-mer control), as written by the kernel.\n")
assert new_card.split("---", 2)[1] == front, "front matter changed"

lines = [l for l in manifest.splitlines() if l.strip()]
drop = {"./README.md"} | {f"./{DEST}/{n}" for n in local}
kept = [l for l in lines if l.split(None, 1)[1].strip() not in drop]
assert len(kept) == len(lines) - 1, "unexpected manifest structure (the README.md line should be the only one dropped)"
Path("/kaggle/working").mkdir(exist_ok=True)
Path("/kaggle/working/README.md").write_text(new_card, encoding="utf-8")
new_lines = kept + [f"{sha('/kaggle/working/README.md')}  ./README.md"] + [f"{local_sha[n]}  ./{DEST}/{n}" for n in sorted(local)]
Path("/kaggle/working/MANIFEST.sha256").write_text("\n".join(new_lines) + "\n")

# %% [markdown]
# ## 3. One commit to the Hub, then verify by downloading the files back

# %%
ops = [CommitOperationAdd(f"{DEST}/{n}", p) for n, p in local.items()]
ops += [CommitOperationAdd("README.md", "/kaggle/working/README.md"), CommitOperationAdd("MANIFEST.sha256", "/kaggle/working/MANIFEST.sha256")]
info = api.create_commit(REPO, ops, repo_type="dataset", commit_message="add run 15 per-window predictions, update card and manifest")
print(info.commit_url)

ok = True
for n in local:
    back = hf_hub_download(REPO, f"{DEST}/{n}", repo_type="dataset", token=api.token, revision=info.oid, force_download=True)
    same = sha(back) == local_sha[n]
    ok &= same
    print(n, "hash match" if same else "HASH MISMATCH")
final_man = open(hf_hub_download(REPO, "MANIFEST.sha256", repo_type="dataset", token=api.token, revision=info.oid, force_download=True)).read()
ok &= all(local_sha[n] in final_man for n in local)
print("H1" if ok else "H0")
assert ok
