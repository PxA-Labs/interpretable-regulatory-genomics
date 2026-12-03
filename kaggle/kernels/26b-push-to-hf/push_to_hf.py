# %% [markdown]
# # 26b - publish notebook-26 models and cluster assignments to private Hugging Face repos from inside Kaggle (no local download)
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook. The token is read from the secret and never printed.
# Model repo (one per experiment): PxALabs/irg-clustered-resplit-models  = models of kernel irg-26-clustered-resplit (XGBoost .ubj, CNN .pt, per split scheme), result tables, SHA-256 manifest.
# Dataset repo: PxALabs/irg-cluster-assignments = per-window cluster ids and cluster-split assignments from kernel irg-26a-cluster-validate, validation tables.
# Both repos are created PRIVATE and nothing is made public.

# %%
import glob, hashlib, shutil
from pathlib import Path
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

tok = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=tok)


def push(repo, repo_type, files, subdirs, msg):
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    stage = Path(f"/kaggle/working/stage_{repo.split('/')[1]}")
    shutil.rmtree(stage, ignore_errors=True)
    man = {}
    for sub, paths in zip(subdirs, files):
        (stage / sub).mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy(p, stage / sub / Path(p).name)
            man[f"{sub}/{Path(p).name}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    (stage / "MANIFEST.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(man.items())))
    api.upload_folder(folder_path=str(stage), repo_id=repo, repo_type=repo_type, commit_message=msg)
    print("uploaded", len(man), "files to", repo, "(private)")


models = sorted(glob.glob("/kaggle/input/**/models/*.ubj", recursive=True) + glob.glob("/kaggle/input/**/models/*.pt", recursive=True))
res26 = sorted(p for p in glob.glob("/kaggle/input/**/results/*", recursive=True) if Path(p).suffix in (".csv", ".json") and "clusters_" not in p and "validation_alignment" not in p)
assert models, "no models found; attach kernel irg-26-clustered-resplit"
push("PxALabs/irg-clustered-resplit-models", "model", [models, res26], ["models", "results"], "notebook 26 models, result tables, manifest")

assign = sorted(glob.glob("/kaggle/input/**/results/clusters_*.csv.gz", recursive=True))
val = sorted(p for p in glob.glob("/kaggle/input/**/results/*", recursive=True) if Path(p).name.startswith(("validation_", "cluster_stats", "background_jaccard")) or Path(p).name == "protocol.json")
assert assign, "no cluster assignments found; attach kernel irg-26a-cluster-validate"
push("PxALabs/irg-cluster-assignments", "dataset", [assign, val], ["assignments", "validation"], "notebook 26a cluster assignments and validation tables")
