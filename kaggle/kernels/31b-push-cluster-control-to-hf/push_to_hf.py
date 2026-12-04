# %% [markdown]
# # 31b - add the notebook-31 (label-stratified cluster control) models and small result tables to the EXISTING private repo PxALabs/irg-clustered-resplit-models, from inside Kaggle
# Needs a Kaggle Secret named HF_TOKEN (write access) attached to this notebook. The token is read from the secret and never printed.
# Only adds files; every name is prefixed 'control_' (models/control_<biosample>_stratified_<family>_s<seed>.{ubj,pt}; results/control_<file>), so nothing from notebook 26 is overwritten
# (the script asserts this against the current repo file list). The repo is not created and its visibility and licence are not touched (the script stops if the repo does not exist).
# Results include the small per-window stratified assignments (csv.gz), the stratified-split predictions (parquet) and the result tables. Only kernel irg-31-cluster-control is attached.

# %%
import glob, hashlib, shutil
from pathlib import Path
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-clustered-resplit-models"
tok = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=tok)
api.repo_info(REPO, repo_type="model")  # must already exist; raises otherwise
existing = set(api.list_repo_files(REPO, repo_type="model"))

models = sorted(p for p in glob.glob("/kaggle/input/**/models/*", recursive=True) if Path(p).suffix in (".ubj", ".pt"))
res = sorted(p for p in glob.glob("/kaggle/input/**/results/*", recursive=True) if Path(p).suffix in (".csv", ".json", ".parquet", ".gz"))
assert models and all("_stratified_" in Path(p).name for p in models), "expected only stratified models; attach only kernel irg-31-cluster-control"
assert res, "no result files found"

stage = Path("/kaggle/working/stage_control")
shutil.rmtree(stage, ignore_errors=True)
man = {}
for sub, paths in (("models", models), ("results", res)):
    (stage / sub).mkdir(parents=True, exist_ok=True)
    for p in paths:
        name = "control_" + Path(p).name
        assert f"{sub}/{name}" not in existing, f"would overwrite {sub}/{name}"
        shutil.copy(p, stage / sub / name)
        man[f"{sub}/{name}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
(stage / "MANIFEST_control.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(man.items())))
api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="model", commit_message="notebook 31 label-stratified cluster control: models, result tables, manifest (control_ prefix)")
print("uploaded", len(man), "files to", REPO, ":", sorted(man))
