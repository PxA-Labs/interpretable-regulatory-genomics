# %% [markdown]
# # 22b - publish notebook-22 models to a private Hugging Face repo from inside Kaggle (no local download)
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook. The token is read from the secret and never printed.
# Uploads: the CNN state dicts (.pt) and XGBoost models (.ubj) of kernel irg-22-planted-grammar (n_train = 3000 pairs cells), a SHA-256 manifest,
# and the small result tables. One model repo for the whole experiment. Repo is created PRIVATE.

# %%
import glob, hashlib, shutil
from pathlib import Path
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-planted-grammar"
tok = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=tok)
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
models = sorted(glob.glob("/kaggle/input/**/models/*.pt", recursive=True) + glob.glob("/kaggle/input/**/models/*.ubj", recursive=True))
assert models, "no models found; attach kernel irg-22-planted-grammar (full run)"
stage = Path("/kaggle/working/stage")
(stage / "models").mkdir(parents=True, exist_ok=True)
(stage / "results").mkdir(exist_ok=True)
man = {}
for p in models:
    shutil.copy(p, stage / "models" / Path(p).name)
    man[Path(p).name] = hashlib.sha256(open(p, "rb").read()).hexdigest()
for p in glob.glob("/kaggle/input/**/results/*.csv", recursive=True) + glob.glob("/kaggle/input/**/results/*.json", recursive=True):
    shutil.copy(p, stage / "results" / Path(p).name)
(stage / "MANIFEST.sha256").write_text("".join(f"{h}  models/{n}\n" for n, h in sorted(man.items())))
(stage / "README.md").write_text(
    "Models from notebook 22 (planted motif-pair grammar on real GM12878 backgrounds). Synthetic motifs ACTAGTCA / GGTATCCT. "
    "File names: <arm>_g<gap>_n<train pairs>_<family>_s<seed>. CNN weights are PyTorch state dicts (architectures in the notebook source); "
    "XGBoost models are .ubj. Research artefacts, not predictors of real regulatory activity.\n"
)
api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="model", commit_message="notebook 22 models, results tables, manifest")
print("uploaded", len(man), "models to", REPO, "(private)")
