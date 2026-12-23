"""Experiment 40 (probe 3): dump the DNASE metadata table and match our biosamples.

Usage: python probe3.py        Needs secret ALPHAGENOME_API_KEY. Metadata only, no predictions.
"""
import os, subprocess, sys

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "alphagenome"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
from alphagenome.models import dna_client

dna_model = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])
md = dna_model.output_metadata()
dn = md.dnase  # a pandas DataFrame: one row per DNASE track
print("DNASE columns:", list(dn.columns), "rows:", len(dn), flush=True)
print(dn.head(10).to_string(), flush=True)

# candidate CURIEs (Cell Ontology / Cellosaurus / EFO) for our biosamples
cands = {
    "tcell_naive_cd8": ["CL:0002404", "CL:0000625", "CL:0000084"],
    "k562": ["CLO:0000501", "CLO:0000560", "EFO:0002060", "CL:0000560", "EFO:0000023"],
    "gm12878": ["CLO:0000562", "EFO:0002061", "CL:0000562", "EFO:0001187"],
}
name_col = "name" if "name" in dn.columns else dn.columns[0]
names = set(dn[name_col].astype(str))
for label, terms in cands.items():
    print(f"\n{label}:", {t: (t in names) for t in terms}, flush=True)

# also search every column for our biosample names as text
for kw in ("K562", "GM12878", "T cell", "lymphoblast", "CD8"):
    hits = dn[dn.apply(lambda row: kw.lower() in " ".join(str(v) for v in row.values).lower(), axis=1)]
    print(f"\ntext match '{kw}': {len(hits)} rows", flush=True)
    if len(hits):
        print(hits.to_string(), flush=True)
print("\nALL DNASE track names:", flush=True)
print(sorted(names), flush=True)
print("PROBE3 DONE", flush=True)
