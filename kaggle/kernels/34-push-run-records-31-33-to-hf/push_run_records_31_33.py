# %% [markdown]
# # 34 - publish the run records of notebooks 31-33 to Hugging Face from inside Kaggle (no local download)
# Housekeeping, not an experiment. Follow-up to notebook 30 (same method, later runs). Needs a Kaggle Secret HF_TOKEN (write access to PxALabs) attached to this notebook; it is never printed.
#
# **What it does.** Clones the public project repository, then uploads every file under `experiments/runs/<run>/` and every write-up under
# `docs/results/` that is missing from `PxALabs/irg-experiment-runs` (as `runs/<run>/...` and `results_docs/...`, the repo's existing layout),
# appends their SHA-256 lines to the root `MANIFEST.sha256`, and updates the card (title range, a note on the counts, and a table of runs 31-33
# taken verbatim from `experiments/REGISTRY.md`). Existing files are never overwritten or deleted. The card's `viewer: false` and licence stay untouched.
#
# **Precommitted rule.** H1: after the upload every uploaded path is present on the Hub and its re-downloaded SHA-256 equals the local one.
# H0: anything else (reported, not hidden). Files above 50 MB are skipped and listed. Re-running is safe: nothing already on the Hub is re-uploaded.

# %%
import hashlib, re, subprocess, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-experiment-runs"
api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
subprocess.run(["git", "clone", "--depth", "1", "https://github.com/PxA-Labs/interpretable-regulatory-genomics", "/kaggle/working/src"], check=True)
SRC = Path("/kaggle/working/src")
print("commit", subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# %% [markdown]
# ## 1. Work out what is missing

# %%
on_hub = set(api.list_repo_files(REPO, repo_type="dataset"))
wanted = {}
for run in sorted((SRC / "experiments/runs").iterdir()):
    if run.is_dir() and re.match(r"2026\d{4}_irg-3[1-3]", run.name):
        for f in sorted(run.rglob("*")):
            if f.is_file():
                wanted[f"runs/{run.name}/{f.relative_to(run).as_posix()}"] = f
for f in sorted((SRC / "docs/results").glob("*.md")):
    wanted[f"results_docs/{f.name}"] = f
missing = {k: v for k, v in wanted.items() if k not in on_hub}
too_big = {k: v.stat().st_size for k, v in missing.items() if v.stat().st_size > 50 * 2**20}
missing = {k: v for k, v in missing.items() if k not in too_big}
print(len(wanted), "candidate files;", len(missing), "missing on the Hub;", "skipped (>50 MB):", too_big)
for k in missing:
    print("  +", k)

# %% [markdown]
# ## 2. Upload the missing files (one commit)

# %%
from huggingface_hub import CommitOperationAdd
if missing:
    api.create_commit(REPO, repo_type="dataset", commit_message="Add run records and write-ups of notebooks 31-33",
                      operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in missing.items()])
    print("uploaded", len(missing))

# %% [markdown]
# ## 3. Manifest and card

# %%
man_p = hf_hub_download(REPO, "MANIFEST.sha256", repo_type="dataset", token=api.token, local_dir=tempfile.mkdtemp())
man = Path(man_p).read_text()
have = {l.split("  ", 1)[1].strip() for l in man.splitlines() if "  " in l}
add = "".join(f"{sha(v)}  ./{k}\n" for k, v in sorted(missing.items()) if f"./{k}" not in have)
if add:
    if not man.endswith("\n"):
        man += "\n"
    api.upload_file(path_or_fileobj=(man + add).encode(), path_in_repo="MANIFEST.sha256", repo_id=REPO, repo_type="dataset",
                    commit_message="Manifest: add runs 31-33")
    print("manifest lines added:", add.count("\n"))

card_p = hf_hub_download(REPO, "README.md", repo_type="dataset", token=api.token, local_dir=tempfile.mkdtemp())
card = Path(card_p).read_text()
if "### Runs 31-33" in card:
    print("card already updated; skipped")
else:
    rows = []
    for l in (SRC / "experiments/REGISTRY.md").read_text().splitlines():
        if l.startswith("| `20261205_"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if len(c) != 6:
                print("row skipped (cells != 6):", l[:60])
                continue
            rows.append(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4].replace('docs/results/', 'results_docs/')} |")
    assert rows, "no registry rows found"
    table = ("### Runs 31-33 (added 2026-12-06)\n\n"
             "Rows are copied from the project's `experiments/REGISTRY.md`; read the write-up in `results_docs/` before quoting a number. "
             "Models and large outputs of these runs are in separate repositories (see the Published artefacts column of the registry).\n\n"
             "| run | notebook | question | headline | write-up |\n|:--|:--|:--|:--|:--|\n" + "\n".join(rows) + "\n\n")
    n0 = card.count("(notebooks 01-29)")
    card = card.replace("(notebooks 01-29)", "(notebooks 01-33)")
    key = "## Data used by the runs"
    assert key in card
    card = card.replace("## Data used by the runs", table + "## Data used by the runs", 1)
    note = "Runs 31-33 (and the timing smokes of notebook 33) were added on 2026-12-06; the counts in the first line refer to runs 01-15 only."
    m = re.search(r"^Runs 17-29 were added on 2026-12-04.*$", card, flags=re.M)
    assert m
    card = card[:m.end()] + "\n\n" + note + card[m.end():]
    assert "viewer: false" in card and "license: cc-by-4.0" in card
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=REPO, repo_type="dataset", commit_message="Card: runs 31-33")
    print("card updated; title replacements:", n0, "; rows:", len(rows))

# %% [markdown]
# ## 4. Verify (hash round trip)

# %%
after = set(api.list_repo_files(REPO, repo_type="dataset"))
absent = [k for k in missing if k not in after]
bad = []
tmp = tempfile.mkdtemp()
for k, v in missing.items():
    p = hf_hub_download(REPO, k, repo_type="dataset", token=api.token, local_dir=tmp)
    if sha(p) != sha(v):
        bad.append(k)
print("absent after upload:", absent)
print("hash mismatches:", bad)
print("VERDICT:", "H1" if not absent and not bad else "H0")
sys.exit(0 if not absent and not bad else 1)
