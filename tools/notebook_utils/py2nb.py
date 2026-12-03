"""Convert a percent-format .py (cells split by '# %%' or '# %% [markdown]') to a .ipynb.

Usage: python tools/notebook_utils/py2nb.py in.py out.ipynb [--smoke]
--smoke rewrites the SMOKE switch line so the notebook runs in smoke mode on Kaggle.
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
smoke = "--smoke" in sys.argv
lines = open(src).read().split("\n")
cells, cur, kind = [], [], None


def flush():
    global cur, kind
    body = list(cur)
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    if body:
        if kind == "markdown":
            body = [(ln[2:] if ln.startswith("# ") else ln.lstrip("#")) for ln in body]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": [x + "\n" for x in body[:-1]] + [body[-1]]})
        else:
            if smoke:
                body = ['SMOKE = True' if ln.startswith('SMOKE = os.environ.get("IRG_SMOKE")') else ln for ln in body]
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [x + "\n" for x in body[:-1]] + [body[-1]]})
    cur = []


for ln in lines:
    if ln.startswith("# %%"):
        flush()
        kind = "markdown" if "[markdown]" in ln else "code"
    else:
        cur.append(ln)
flush()
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(dst, "w"), indent=1)
