"""Build a Kaggle notebook (.ipynb) from a '# %%' / '# %% [markdown]' cell-marked .py source.

usage: python tools/notebook_utils/py2nb.py SRC.py OUT.ipynb
"""
import json
import re
import sys

src = open(sys.argv[1]).read()
parts = re.split(r"^# %%(?: \[markdown\])?\n", src, flags=re.M)
marks = re.findall(r"^# %%( \[markdown\])?\n", src, flags=re.M)
cells = []
for body, mk in zip(parts[1:], marks):
    if mk:
        txt = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.rstrip("\n").split("\n"))
        cells.append({"cell_type": "markdown", "metadata": {}, "source": txt.splitlines(True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.rstrip("\n").splitlines(True)})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
if len(sys.argv) > 3 and sys.argv[3] == "smoke":  # prepend a cell that switches the notebook to its smoke-test mode
    nb["cells"].insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ["import os\n", 'os.environ["IRG_SMOKE"] = "1"']})
json.dump(nb, open(sys.argv[2], "w"), indent=1)
