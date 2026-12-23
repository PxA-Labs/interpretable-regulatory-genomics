"""Experiment 40 (probe): verify the AlphaGenome API, find biosample conditions, measure rates.

Precommitted design: docs/research/alphagenome_baseline_plan.md. This probe makes no claim and
applies no rule; it only prints (1) the client API surface, (2) conditions matching our biosamples,
(3) a few sample predictions for our windows, (4) observed request rate.

Usage: python probe.py BIOSAMPLE [N_SAMPLE]
  BIOSAMPLE: tcell | k562 | gm12878      N_SAMPLE: windows to score (default 5)
Needs secret ALPHAGENOME_API_KEY. Inputs mounted read-only: /input/win (PxALabs/irg-lm-windows).
"""
import os, subprocess, sys, time

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "alphagenome", "pandas", "pyarrow"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
assert r.returncode == 0
import pandas as pd

try:
    from alphagenome.models.v2 import dna_client
    from alphagenome.data import genome
    print("using v2 client", flush=True)
except ImportError:
    from alphagenome.models import dna_client
    from alphagenome.data import genome
    print("using v1 client (no models.v2 in installed version)", flush=True)

key = os.environ["ALPHAGENOME_API_KEY"]
bio = sys.argv[1]
n_sample = int(sys.argv[2]) if len(sys.argv) > 2 else 5
kw = {"tcell": "T cell", "k562": "K562", "gm12878": "GM12878"}[bio]

dna_model = dna_client.create(key)
print("client methods:", [x for x in dir(dna_model) if not x.startswith("_")], flush=True)
try:
    print("SEQUENCE_LENGTH_1MB:", dna_client.SEQUENCE_LENGTH_1MB, flush=True)
except Exception as e:
    print("no SEQUENCE_LENGTH_1MB attr:", e, flush=True)

# 1. metadata / conditions: dump the output metadata table and search for our biosamples
kw = {"tcell": "T cell", "k562": "K562", "gm12878": "GM12878"}[bio]
try:
    md = dna_model.output_metadata()
    print("output_metadata type:", type(md), flush=True)
    if hasattr(md, "columns"):
        print("columns:", list(md.columns), flush=True)
        print("n rows:", len(md), flush=True)
        print("output types:", md.iloc[:, 0].value_counts().to_dict() if len(md.columns) else "?", flush=True)
        col = None
        for c in md.columns:
            if md[c].astype(str).str.contains(kw, case=False).any():
                col = c; break
        if col:
            hits = md[md[col].astype(str).str.contains(kw, case=False)]
            print(f"rows matching '{kw}' in column '{col}':", len(hits), flush=True)
            print(hits.head(20).to_string(), flush=True)
        else:
            print(f"no metadata rows match '{kw}'", flush=True)
            # dump a few DNASE rows to see the ontology format
            if "output_type" in md.columns:
                dn = md[md.output_type.astype(str).str.contains("DNASE", case=False)]
                print("sample DNASE rows:", flush=True)
                print(dn.head(10).to_string(), flush=True)
            else:
                print(md.head(10).to_string(), flush=True)
except Exception as e:
    print("output_metadata() failed:", repr(e), flush=True)

# 2. sample predictions on our windows, with required kwargs
d = pd.read_parquet(f"/input/win/{bio}_gc_matched.parquet")
te = d[d.split == "test"].head(n_sample)
print("scoring", len(te), "windows of", bio, flush=True)
req = None
for cand in ("DNASE", "dna_client.OutputType.DNASE"):
    try:
        req = [dna_client.OutputType.DNASE]
        break
    except Exception:
        pass
for _, row in te.iterrows():
    iv = genome.Interval(chromosome=row.chrom, start=row.start, end=row.end)
    iv1mb = iv.resize(dna_client.SEQUENCE_LENGTH_1MB)
    t0 = time.time()
    for terms in (["blood"], ["UBERON:0000178"], []):
        try:
            out = dna_model.predict_interval(interval=iv1mb, requested_outputs=req, ontology_terms=terms)
            dt = time.time() - t0
            print(f"predict_interval ok with terms {terms} in {dt:.2f}s", flush=True)
            print("  output attrs:", [x for x in dir(out) if not x.startswith("_")][:40], flush=True)
            print("  str:", str(out)[:800], flush=True)
            break
        except Exception as e:
            print(f"predict_interval failed with terms {terms}:", repr(e), flush=True)
print("PROBE DONE", flush=True)
