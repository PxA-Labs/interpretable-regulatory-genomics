"""Build 19_specificity.ipynb from 19_specificity.py (cells split on '# %%').

  python build_ipynb.py            # full version (the committed notebook)
  python build_ipynb.py --smoke    # sets IRG_SMOKE=1 in the first code cell (smoke run only)
"""
import json, sys
from pathlib import Path

here = Path(__file__).parent
chunks = ("\n" + (here / "19_specificity.py").read_text()).split("\n# %%")[1:]
cells, first_code = [], True
for chunk in chunks:
    lines = ("# %%" + chunk).strip("\n").split("\n")
    body = lines[1:]
    if lines[0].startswith("# %% [markdown]"):
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body)
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    else:
        code = "\n".join(body)
        if first_code and "--smoke" in sys.argv:
            code = "import os\nos.environ['IRG_SMOKE'] = '1'\n" + code
        first_code = False
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(True)})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(here / "19_specificity.ipynb").write_text(json.dumps(nb, indent=1))
print(len(cells), "cells")
