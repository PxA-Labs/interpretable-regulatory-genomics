# tools/

Developer utilities that are not part of the installable `src/` package.

| Folder | Purpose |
|---|---|
| `docs_build/` | Build helpers for the PDF/HTML reports (`html_to_pdf.py`, `parse_tomtom.py`) |
| `notebook_utils/` | Sanity checks for notebooks (`verify_phase2_pipeline.py`) |
| `analysis/` | Analysis scripts re-used by write-ups (`wave1_uncertainty.py`, `motif_stability.py`) |
| `data/` | Data preparation helpers (`repeat_annotation.py`: per-window repeat coverage from the UCSC `rmsk` track) |
| `figures/` | Figure generation (`make_figures.py`) |
| `hf/` | Hugging Face export and verification helpers for model weights and datasets (`export_*`, `verify_xgb_models.py`, `upload_dataset.py`) |

One-off scripts (GitHub comment posting, notebook dumping) are intentionally **not** kept in the repository.
