# %% [markdown]
# # 23b - publish notebook-23 models and tables to ONE private Hugging Face model repo from inside Kaggle (no local download)
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook. The token is read from the secret and never printed.
# Uploads: the validation-best model of each family (xgb .ubj, two CNN .pt state dicts, their config .json), the per-trial tables (validation and test AUROC, configs),
# budget curves, gap tables, protocol, and a SHA-256 manifest. Repo is created PRIVATE and is never made public here.

# %%
import glob, hashlib, shutil
from pathlib import Path
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-tuning-budget"
tok = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=tok)
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
files = sorted(glob.glob("/kaggle/input/**/models/*", recursive=True))
assert files, "no models found; attach kernel irg-23-tuning-budget"
stage = Path("/kaggle/working/stage")
(stage / "models").mkdir(parents=True, exist_ok=True)
(stage / "results").mkdir(exist_ok=True)
man = {}
for p in files:
    shutil.copy(p, stage / "models" / Path(p).name)
    man[f"models/{Path(p).name}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
for p in glob.glob("/kaggle/input/**/results/*.csv", recursive=True) + glob.glob("/kaggle/input/**/results/protocol.json", recursive=True):
    shutil.copy(p, stage / "results" / Path(p).name)
    man[f"results/{Path(p).name}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
(stage / "MANIFEST.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(man.items())))
api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="model", commit_message="notebook 23 best models per family, trial and curve tables, manifest")
print("uploaded", len(man), "files to", REPO, "(private)")
