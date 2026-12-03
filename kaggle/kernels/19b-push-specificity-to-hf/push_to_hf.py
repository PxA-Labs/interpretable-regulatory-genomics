# %% [markdown]
# # 19b - publish the notebook-19 run record to the private Hugging Face run-records dataset from inside Kaggle (no local download)
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook; the token is read from the secret and never printed.
# Uploads the result tables, verdict.json, protocol.json and the out-of-fold matched-set predictions of kernel irg-19-specificity to
# PxALabs/irg-experiment-runs under 20261203_irg-19-specificity/. The repo is created PRIVATE only if it does not exist; visibility is never changed.

# %%
import glob, hashlib, shutil
from pathlib import Path
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

REPO, RUN = "PxALabs/irg-experiment-runs", "20261203_irg-19-specificity"
api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
files = [p for p in glob.glob("/kaggle/input/**/results/*", recursive=True) if Path(p).suffix in (".csv", ".json", ".parquet")]
assert files, "no results found; attach kernel irg-19-specificity"
stage = Path("/kaggle/working/stage") / RUN / "results"
stage.mkdir(parents=True, exist_ok=True)
for p in files:
    shutil.copy(p, stage / Path(p).name)
man = "".join(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  results/{p.name}\n" for p in sorted(stage.iterdir()))
(stage.parent / "MANIFEST.sha256").write_text(man)
api.upload_folder(folder_path=str(Path("/kaggle/working/stage") / RUN), path_in_repo=RUN, repo_id=REPO, repo_type="dataset", commit_message=f"{RUN}: results, verdict, predictions")
print("uploaded", len(files), "files to", REPO, "/", RUN)
