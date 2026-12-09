## Description

Summarize the change and the problem it solves.

## Related issue or document

Link the issue (for example `Closes #123`) or the document the change follows (for example `docs/03-technical-design-document.md`).

## Type of change

- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature or experiment (non-breaking change that adds functionality)
- [ ] Refactoring (cleanup, formatting or optimization)
- [ ] Documentation update

## Verification

Describe how you verified the change:

1. Steps to run or test the code (for example `python -m pytest tests/`).
2. The runtime environment (for example Kaggle GPU T4x2, local CPU).
3. Metric outputs (for example AUROC, training time), if applicable.

## Checklist

- [ ] `ruff check .` and `ruff format --check .` pass.
- [ ] Tests pass with `python -m pytest tests/`.
- [ ] I documented complex biological modeling details and assumptions.
- [ ] I used no random split and preserved the canonical chromosome-holdout partition (train chr1-14, X, Y; validation chr15-18; test chr19-22), or I report the deviation.
- [ ] For an experiment, the hypotheses and decision rule were written before the run, and the registry row, run record and write-up are updated.
- [ ] Notebooks run top to bottom and contain no temporary cells.
- [ ] I committed no large files, data or credentials.
- [ ] I updated the documentation or run scripts where needed.
