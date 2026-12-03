"""Convert a '# %%' / '# %% [markdown]' percent-format .py file to a .ipynb (nbformat 4.5). Usage: py2nb.py in.py out.ipynb"""
import json
import sys
import uuid


def convert(src: str) -> dict:
    cells, cur, kind = [], [], None

    def flush():
        if kind is None:
            return
        lines = list(cur)
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        if not lines:
            return
        text = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": text}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            cur, kind = [], ("markdown" if "[markdown]" in line else "code")
        else:
            cur.append(line)
    flush()
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    with open(sys.argv[2], "w") as f:
        json.dump(convert(open(sys.argv[1]).read()), f, indent=1)
