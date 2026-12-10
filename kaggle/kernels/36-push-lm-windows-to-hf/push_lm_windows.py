# %% [markdown]
# # 36 - publish the GC-matched window tables (T cell, K562, GM12878) to the EXISTING private Hugging Face dataset repo PxALabs/irg-lm-windows from inside Kaggle
# Purpose: the language-model stages run on Hugging Face Jobs, which cannot read Kaggle datasets. This notebook only copies existing tables; it computes nothing and makes no claim.
# Needs a Kaggle Secret named HF_TOKEN (write access to the PxALabs org) attached to this notebook. The token is read from the secret and never printed.
# Uploads <biosample>_gc_matched.parquet (sequence, label_binary, split, gc, ...) with a sha256 manifest and row counts per split. Repo visibility is not changed; no repo is created.
# Source data: ENCODE SCREEN v4 cCRE windows packaged in notebook 02; see docs/data/DATA_CARD.md for licence and provenance. The repo stays private until the project owner decides otherwise.

# %%
import glob, hashlib, json, shutil
from pathlib import Path
import pandas as pd
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

REPO = "PxALabs/irg-lm-windows"
BIOS = ["tcell", "k562", "gm12878"]
api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
assert api.repo_exists(REPO, repo_type="dataset"), "target repo must already exist"
stage = Path("/kaggle/working/stage"); stage.mkdir(parents=True, exist_ok=True)
man, counts = {}, {}
for b in BIOS:
    m = glob.glob(f"/kaggle/input/**/{b}_gc_matched.parquet", recursive=True)
    assert len(m) == 1, (b, m)
    shutil.copy(m[0], stage / f"{b}_gc_matched.parquet")
    d = pd.read_parquet(m[0], columns=["sequence", "label_binary", "split"])
    assert d.sequence.str.len().eq(1000).all(), "all windows must be 1,000 bp"
    counts[b] = {s: int(n) for s, n in d.split.value_counts().items()} | {"total": int(len(d))}
    man[f"{b}_gc_matched.parquet"] = hashlib.sha256(open(m[0], "rb").read()).hexdigest()
print(json.dumps(counts, indent=1))
assert sum(c["total"] for c in counts.values()) == 328505, "expected 328,505 windows in total"
(stage / "MANIFEST.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(man.items())))
(stage / "counts.json").write_text(json.dumps(counts, indent=1))
api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="dataset", commit_message="GC-matched window tables for the three biosamples, manifest and per-split counts")
print("uploaded", len(man), "tables to", REPO, "(visibility unchanged)")
