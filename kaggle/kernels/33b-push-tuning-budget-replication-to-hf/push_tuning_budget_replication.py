# %% [markdown]
# # 33b - publish notebook-33 models and tables (K562, T cell) to the EXISTING private Hugging Face model repo PxALabs/irg-tuning-budget from inside Kaggle (no local download)
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook. The token is read from the secret and never printed.
# Adds files only: the validation-best XGBoost and cnn_conv model of each biosample (names prefixed k562_ / tcell_, like the existing gm12878_ files), config .json, per-trial and curve tables
# (prefixed by biosample), protocol, and a separate manifest MANIFEST_33.sha256 (the existing MANIFEST.sha256 is not touched). Repo visibility and licence are not changed; no repo is created.

# %%
import glob, hashlib, shutil
from pathlib import Path
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-tuning-budget"
PREFIXES = ("k562_", "tcell_")
tok = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=tok)
assert api.repo_exists(REPO, repo_type="model"), "target repo must already exist"
files = sorted(p for p in glob.glob("/kaggle/input/**/models/*", recursive=True) if Path(p).name.startswith(PREFIXES))
assert files, "no k562_/tcell_ models found; attach kernels irg-33-tuning-budget-replication and ...-tcell"
stage = Path("/kaggle/working/stage")
(stage / "models").mkdir(parents=True, exist_ok=True)
(stage / "results").mkdir(exist_ok=True)
man = {}
for p in files:
    shutil.copy(p, stage / "models" / Path(p).name)
    man[f"models/{Path(p).name}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
res = [p for p in glob.glob("/kaggle/input/**/results/*", recursive=True) if Path(p).name.startswith(PREFIXES)]
for p in res:
    shutil.copy(p, stage / "results" / Path(p).name)
    man[f"results/{Path(p).name}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
(stage / "MANIFEST_33.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(man.items())))
api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="model", commit_message="notebook 33 replication: K562 and T cell best models per family, trial and curve tables, manifest")
print("uploaded", len(man), "files to", REPO, "(visibility unchanged)")
