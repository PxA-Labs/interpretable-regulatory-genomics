"""Stage 1a (experiment 37): embed GC-matched cCRE windows with a pinned DNA language model, on Hugging Face Jobs.

Precommitted design: docs/research/lm_mixture_plan.md (section 5). This script only produces features; it makes no claim and applies no rule.
Usage: python embed.py MODEL VARIANT BIOSAMPLES [LIMIT]
  MODEL: hyenadna_small | caduceus_ph | mistral_dna      VARIANT: pretrained | random (same architecture, seed-0 random weights = control)
  BIOSAMPLES: comma list of tcell,k562,gm12878            LIMIT: optional row cap per biosample (smoke only; never for the full run)
Needs the HF_TOKEN job secret (read from the environment, never printed). Inputs: private dataset PxALabs/irg-lm-windows. Outputs: private dataset PxALabs/irg-lm-embeddings.
Pooling: mean over all token positions of the last hidden state (attention-mask aware), no special tokens. Stored as float16.
"""
import hashlib, json, os, subprocess, sys, time
import numpy as np, pandas as pd, torch
from huggingface_hub import HfApi, hf_hub_download

def jload(p):
    with open(p) as fh:
        return json.load(fh)
def jdump(o, p):
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1)

MODELS = {
    "hyenadna_small": dict(repo="LongSafari/hyenadna-small-32k-seqlen-hf", rev="8fe770c78eb13fe33bf81501612faeddf4d6f331", pip=[], bs=64),
    "caduceus_ph": dict(repo="kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16", rev="b0477522ac5d044ad03578aa724ec8e4bdbd405b",
                        pip=["mamba-ssm==1.2.0.post1", "causal-conv1d==1.2.0.post2", "transformers==4.44.2"], bs=32),
    "mistral_dna": dict(repo="RaphaelMourad/Mistral-DNA-v1-138M-hg38", rev="4c3c8c7b44fae10e63b5902d27c8699feeca7a56", pip=[], bs=32),
}
WIN, OUT = "PxALabs/irg-lm-windows", "PxALabs/irg-lm-embeddings"
name, variant, bios = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
cfg = MODELS[name]
assert variant in ("pretrained", "random") and (limit is None or limit > 0)
tok_hf = os.environ["HF_TOKEN"]
api = HfApi(token=tok_hf)

if cfg["pip"]:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", *cfg["pip"]], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-3000:], flush=True)
    assert r.returncode == 0
from transformers import AutoConfig, AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained(cfg["repo"], trust_remote_code=True, revision=cfg["rev"])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token or tok.unk_token
if variant == "pretrained":
    model = AutoModel.from_pretrained(cfg["repo"], trust_remote_code=True, revision=cfg["rev"])
else:
    torch.manual_seed(0)
    model = AutoModel.from_config(AutoConfig.from_pretrained(cfg["repo"], trust_remote_code=True, revision=cfg["rev"]), trust_remote_code=True)
dev = "cuda"
model = model.to(dev).eval()
print("model", name, variant, "params", sum(p.numel() for p in model.parameters()), "torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)

with open(hf_hub_download(WIN, "MANIFEST.sha256", repo_type="dataset", token=tok_hf)) as fh:
    manifest = dict(l.split("  ")[::-1] for l in fh.read().split("\n") if l)
have = set(api.list_repo_files(OUT, repo_type="dataset"))
tag = f"{name}_{variant}" + (f"_limit{limit}" if limit else "")

for b in bios:
    key = f"{tag}/{b}"
    if f"{key}.npy" in have:
        print("skip (already uploaded)", key); continue
    fn = f"{b}_gc_matched.parquet"
    path = hf_hub_download(WIN, fn, repo_type="dataset", token=tok_hf)
    with open(path, "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if got != manifest[fn]:
        raise SystemExit("table hash differs from manifest: " + fn)
    d = pd.read_parquet(path, columns=["id", "sequence"])
    seqs = d.sequence.tolist()[:limit]
    assert all(len(s) == 1000 for s in seqs)
    embs, t0 = [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(seqs), cfg["bs"]):
        enc = tok(seqs[i:i + cfg["bs"]], return_tensors="pt", padding=True, add_special_tokens=False)
        ids = enc["input_ids"].to(dev)
        m = (enc["attention_mask"] if "attention_mask" in enc else torch.ones_like(enc["input_ids"])).to(dev)
        with torch.no_grad():
            h = model(input_ids=ids)
            h = h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0]
        mm = m.unsqueeze(-1).to(h.dtype)
        embs.append(((h * mm).sum(1) / mm.sum(1)).float().cpu())
        if (i // cfg["bs"]) % 200 == 0:
            print(b, i, len(seqs), round(time.time() - t0), "s", flush=True)
    E = torch.cat(embs).numpy()
    nan = int(np.isnan(E).sum())
    assert nan == 0, f"{nan} NaNs"
    os.makedirs(f"out/{tag}", exist_ok=True)
    np.save(f"out/{key}.npy", E.astype(np.float16))
    meta = dict(model=name, variant=variant, repo=cfg["repo"], revision=cfg["rev"], biosample=b, rows=len(seqs), dim=int(E.shape[1]), nan=nan,
                seconds=round(time.time() - t0, 1), peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), limit=limit,
                id_sha256=hashlib.sha256("".join(d.id.astype(str).tolist()[:limit]).encode()).hexdigest(), pooling="mean over positions, mask aware, no special tokens",
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0), dtype="float16", f32_min=float(E.min()), f32_max=float(E.max()))
    jdump(meta, f"out/{key}.json")
    for ext in ("npy", "json"):
        api.upload_file(path_or_fileobj=f"out/{key}.{ext}", path_in_repo=f"{key}.{ext}", repo_id=OUT, repo_type="dataset", commit_message=f"embeddings {key}")
    print("DONE", json.dumps(meta), flush=True)
