"""Experiment 40 (probe 2): find the DNASE ontology terms for our three biosamples.

Usage: python probe2.py            (dumps matching ontology terms for tcell, k562, gm12878)
Needs secret ALPHAGENOME_API_KEY. Makes no prediction; metadata only.
"""
import os, subprocess, sys

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "alphagenome"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
from alphagenome.models import dna_client

dna_model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])
md = dna_model.output_metadata()
print("OutputMetadata attrs:", [x for x in dir(md) if not x.startswith("_")], flush=True)

dn = md.dnase if hasattr(md, "dnase") else None
print("dnase obj type:", type(dn), flush=True)
meta = getattr(dn, "metadata", None) if dn is not None else None
if meta is None:
    for attr in dir(md):
        if attr.startswith("_"): continue
        obj = getattr(md, attr)
        m = getattr(obj, "metadata", None)
        if m is not None and hasattr(m, "columns"):
            print(f"found table under md.{attr}", flush=True)
            dn, meta = obj, m
            break
if meta is None:
    print("no metadata table found; str(md):", str(md)[:1500], flush=True)
    sys.exit(0)

print("columns:", list(meta.columns), "rows:", len(meta), flush=True)
print(meta.head(5).to_string(), flush=True)
namecol = next((c for c in meta.columns if meta[c].astype(str).str.contains("ontology|curie|term|name|description", case=False).any()), meta.columns[0])
for kw in ("T cell", "CD8", "K562", "GM12878", "lymphoblast", "erythroblast", "blood"):
    hits = meta[meta.apply(lambda r: kw.lower() in str(r.values).lower(), axis=1)]
    print(f"\n=== rows matching '{kw}': {len(hits)}", flush=True)
    if len(hits):
        print(hits.head(15).to_string(), flush=True)
print("PROBE2 DONE", flush=True)
