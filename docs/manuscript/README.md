# Manuscript draft (introduction, methods and results)

Status: **draft for the authors to revise; the results section is a first draft (2026-12-05) and still needs author review; discussion and abstract are not written.** Rules for editing this folder:

- Every statement about our own work must trace to a results document in `docs/results/` or a run record in `experiments/runs/`. Update the draft
  when a result changes (several earlier project claims were later corrected; see `experiments/REGISTRY.md`).
- `[CITE: ...]` marks a citation that is still missing. It says what the reference must support. **Verify each reference against the primary source
  before adding it; do not copy a citation from memory or from a language-model suggestion.**
- Numbers in the methods (counts, splits, parameters) are taken from `docs/data/DATA_CARD.md` and the `protocol.json` files of the runs.

| File | Content |
|---|---|
| `01_introduction.md` | Motivation, gap, contribution, research questions |
| `02_methods.md` | Data, evaluation controls, models, tuning, interpretation, reproducibility, threats to validity |
| `03_results.md` | Results by research question, with every number traced to a `docs/results/` document |
