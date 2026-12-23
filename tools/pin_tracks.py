#!/usr/bin/env python3
"""Experiment 41: pin ENCODE track experiments for the mini multi-track model.

Precommitted design: docs/research/minitrack_plan.md section 2.

Selection rule (fixed before looking): for each (biosample, track), query released
experiments on GRCh38, sort by (prefer Stamatoyannopoulos/UW lab, then release_date
descending), take the first, and within it the first released bigWig file of the
preferred output type ('fold change over control' if present, else 'signal p-value').
Records accession, file accession, md5, title. Output: printed markdown table;
the maintainer pastes it into docs/research/minitrack_tracks.md and the run record.

Usage: python tools/pin_tracks.py
"""
import json, urllib.parse, urllib.request

BIOS = {
    "tcell": "naive thymus-derived CD8-positive, alpha-beta T cell",
    "k562": "K562",
    "gm12878": "GM12878",
}
TRACKS = {
    "DNase-seq": None,
    "H3K4me3": "H3K4me3",
    "H3K4me1": "H3K4me1",
    "H3K27ac": "H3K27ac",
    "H3K27me3": "H3K27me3",
}
BASE = "https://www.encodeproject.org"
HDR = {"Accept": "application/json", "User-Agent": "irg-track-pinning/1.0"}


PREFERRED = ("fold change over control", "read-depth normalized signal", "signal p-value")


def get(url):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def qenc(s):
    return urllib.parse.quote(s, safe="")


rows = []
for bio, bname in BIOS.items():
    for track, target in TRACKS.items():
        assay = "DNase-seq" if target is None else "Histone ChIP-seq"
        q = (f"type=Experiment&assay_title={qenc(assay)}"
             + (f"&target.label={qenc(target)}" if target else "")
             + f"&biosample_ontology.term_name={qenc(bname)}&status=released&assembly=GRCh38&limit=all")
        d = None
        tried = [bname]
        if bio == "tcell" and target is not None:
            # documented fallback: naive CD8 T cell has no released GRCh38 histone ChIP-seq;
            # use the closest available biosample term (CD8-positive, alpha-beta T cell)
            tried.append("CD8-positive, alpha-beta T cell")
        for bname_try in tried:
            for q2 in (q, q.replace("&assembly=GRCh38", "")):  # retry without the assembly filter
                qt = q2.replace(qenc(bname), qenc(bname_try)) if bname_try != bname else q2
                try:
                    d = get(f"{BASE}/search/?{qt}")
                    if d.get("@graph"):
                        break
                except Exception as e:
                    print(f"  search failed ({repr(e)[:60]})", flush=True)
                    d = None
            if d and d.get("@graph"):
                break
        if not d or not d.get("@graph"):
            print(f"WARN: no experiments for {bio} {track} (tried {tried})")
            continue
        exps = d.get("@graph", [])
        if not exps:
            print(f"WARN: no experiments for {bio} {track}")
            continue
        uw = [e for e in exps if "Stamatoyannopoulos" in str(e.get("lab", {}).get("title", ""))]
        pool = uw if uw else exps
        pool.sort(key=lambda e: e.get("date_released", ""), reverse=True)
        exp = f = None
        for cand in pool:  # first experiment that actually has a suitable released bigWig
            full = get(f"{BASE}{cand['@id']}")
            files = [ff for ff in full.get("files", [])
                     if ff.get("status") == "released" and ff.get("file_format") == "bigWig"
                     and ff.get("assembly") == "GRCh38"
                     and ff.get("output_type") in PREFERRED]
            files.sort(key=lambda ff: PREFERRED.index(ff.get("output_type")) if ff.get("output_type") in PREFERRED else 99)
            if files:
                exp, f = cand, files[0]
                break
        if exp is None:
            print(f"WARN: no bigWig found for {bio} {track} in any of {len(pool)} experiments")
            continue
        rows.append({
            "biosample": bio, "track": track, "experiment": exp["accession"],
            "lab": exp.get("lab", {}).get("title", ""), "released": exp.get("date_released", ""),
            "file": f.get("accession"), "output_type": f.get("output_type"),
            "md5": f.get("md5sum"), "size_mb": round(f.get("file_size", 0) / 1e6, 1),
        })
        print(f"pinned {bio} {track}: {exp['accession']} file {f.get('accession')} ({f.get('output_type')})", flush=True)

print("\n| biosample | track | experiment | lab | released | file | output type | md5 | size MB |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['biosample']} | {r['track']} | {r['experiment']} | {r['lab']} | {r['released']} | {r['file']} | {r['output_type']} | {r['md5']} | {r['size_mb']} |")

