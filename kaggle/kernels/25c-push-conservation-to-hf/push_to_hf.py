# %% [markdown]
# # 25c - publish the phyloP cache table and notebook-25 result tables to a PRIVATE Hugging Face dataset repo from inside Kaggle (no local download)
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook. The token is read from the secret and never printed.
# Uploads outputs of kernels irg-25a-fetch-phylop (per-window phyloP summaries, per-base test arrays, threshold sub-samples) and irg-25-conservation (result tables).
# Repo PxALabs/irg-conservation-phylop is created PRIVATE. Nothing is made public here; the licence/terms question for redistributing UCSC phyloP-derived values is left to the owner.

# %%
import glob, hashlib, shutil
from pathlib import Path
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-conservation-phylop"
api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
stage = Path("/kaggle/working/stage")
stage.mkdir(parents=True, exist_ok=True)
pats = ["windows_*.parquet", "perbase_*_test.npy", "test_windows_keys.parquet", "q1_*.csv", "q2_*.csv"]
copied = {}
for pat in pats:
    for p in glob.glob(f"/kaggle/input/**/{pat}", recursive=True):
        shutil.copy(p, stage / Path(p).name)
        copied[Path(p).name] = hashlib.sha256(open(p, "rb").read()).hexdigest()
# two kernels each write a protocol.json: keep both under distinct names
for p in glob.glob("/kaggle/input/**/protocol.json", recursive=True):
    tag = "25a" if "25a" in p else ("25" if "irg-25-conservation" in p else Path(p).parent.parent.name)
    shutil.copy(p, stage / f"protocol_{tag}.json")
assert "windows_phylop100.parquet" in copied, "attach kernel irg-25a-fetch-phylop"
(stage / "MANIFEST.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(copied.items())))
(stage / "README.md").write_text("""---
license: other
tags: [genomics, regulatory-elements, conservation, phyloP]
---
# phyloP cache for ENCODE regulatory-element windows (hg38), experiment W3.2 of interpretable-regulatory-genomics

Per-window summaries of UCSC phyloP (100-way vertebrates; 30-way and Zoonomia 241-way for test-chromosome windows) queried remotely with pyBigWig
(source files: hgdownload.soe.ucsc.edu goldenPath/hg38/phyloP100way, phyloP30way, cactus241way). Sign kept; NaN = no alignment.
`windows_phylop100.parquet`: key = chrom:start-end (0-based half-open, 1,000 bp), summaries over non-CpG bases (CpG = C and G of reference CG), 60-bin histogram h00..h59 on [-20, 10] step 0.5.
`perbase_*_test.npy`: float16 per-base values for the test-chromosome windows (row order = `test_windows_keys.parquet`). `q1_*.csv`, `q2_*.csv`: result tables of notebook 25.
Check UCSC terms of use before any redistribution; this repo is private.
""")
api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="dataset", commit_message="phyloP cache and notebook-25 tables")
print("uploaded", len(copied), "files to", REPO, "(private)")
