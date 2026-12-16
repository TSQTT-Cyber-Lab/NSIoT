"""Build nsiot_v4_kaggle.ipynb from the project files.

The notebook is self-contained: each module is written to /kaggle/working/nsiot_v4
with %%writefile, so it runs on Kaggle without uploading a code dataset.
Re-run this script after editing any module:  python tools/build_notebook.py
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["nsiot/__init__.py", "nsiot/config.py", "nsiot/data_sources.py", "nsiot/adapters.py",
         "nsiot/pipeline.py", "nsiot/rules.py", "nsiot/models.py", "nsiot/calibrate.py",
         "nsiot/experiments.py", "nsiot/summarize.py", "run_all.py",
         "scripts/ids_metrics.py", "scripts/make_figures.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [md("""
# NSIoT v4: rerun of the JSTIS revision experiments

This notebook reruns every experiment in the v4 manuscript (E1–E5, leakage check, ablation E3,
cost E4, faithfulness) with the protocol of Section IV, and writes the CSV files that
`make_figures.py` and `ids_metrics.py` read, plus the tables that fill the [TBF] cells.

**No result in this notebook is pre-filled.** Every number comes from the run.

**Before running**
1. Settings → Accelerator: **None (CPU)**. The protocol fixes 2 CPU threads; no GPU is used.
2. Settings → Internet: **On** (downloads from the pinned Hugging Face mirrors and the Stratosphere
   IoT-23 server), *or* attach the raw datasets with *Add Input* and keep Internet off.
3. Run the cells in order. Each experiment cell can be re-run after a session restart:
   finished (dataset, model, seed) rows are skipped.

Settings marked CONFIRM in `nsiot/config.py` are choices the manuscript does not state.
Check them before the full run (see README).
"""),
         code("""
import os, sys
WORK = "/kaggle/working/nsiot_v4" if os.path.isdir("/kaggle") else os.path.abspath("nsiot_v4")
for d in ("nsiot", "scripts"):
    os.makedirs(os.path.join(WORK, d), exist_ok=True)
os.chdir(WORK)
print(WORK)
"""),
         code("""
# xgboost, lightgbm, torch, scipy, sklearn and matplotlib are preinstalled on Kaggle.
# huggingface_hub is needed only for downloads.
%pip install -q huggingface_hub
import torch, xgboost, lightgbm, sklearn, pandas, numpy
print(torch.__version__, xgboost.__version__, lightgbm.__version__, sklearn.__version__,
      pandas.__version__, numpy.__version__)
"""),
         md("## 1. Write the project files")]

for rel in FILES:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        src = f.read()
    cells.append(code(f"%%writefile {rel}\n" + src))

cells += [
    md("""
## 2. Settings and data check

Override any setting with `--set key=value` (for example `class_cap=8000`).
`OUT` keeps all results; copy it out of `/kaggle/working` before the session ends.
`--check-data` only finds the raw files and checks the columns, it trains nothing.
"""),
    code("""
import subprocess, sys
OUT = "results"
COMMON = ["--out", OUT, "--cache", "data_cache"]

def run(*args):
    # Run run_all.py in its own process and always show how it ended.
    # A run killed for lack of memory prints nothing by itself; the exit code says so.
    cmd = [sys.executable, "-u", "-X", "faulthandler", "run_all.py", *args, *COMMON]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    note = {-9: " (killed: out of memory)", 137: " (killed: out of memory)", -11: " (crash: segmentation fault)"}
    print(f"EXIT CODE {rc}{note.get(rc, '')}", flush=True)
    return rc

run("--check-data")
"""),
    md("""
## 3. Experiments

Run times depend on the CPU. Each neural run is capped at 2.5 minutes of training (v4 protocol),
so E1 is at most about 5 datasets × 4 neural models × 5 seeds × 2.5 min ≈ 4 h 10 min,
plus the tree models. Kaggle stops a session after 12 hours; split the work across sessions if
needed (for example one dataset per session with `--datasets`).
"""),
    code("""
# Prepare each dataset in its own process: a failure shows which dataset and why,
# and the others still go through. Results are cached in OUT/prep_cache.
DATASETS = ["TON_IoT", "Edge-IIoTset", "BoT-IoT", "IoT-23", "CICIoT2023"]
prep_status = {d: run("--prepare-only", "--datasets", d) for d in DATASETS}
print(prep_status)
import json, os
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "prep_status.json"), "w") as fh:   # later runs skip failed datasets
    json.dump(prep_status, fh, indent=1)
READY = [d for d in DATASETS if prep_status[d] == 0]
print("ready:", READY)
"""),
    code("""
# E1 one dataset per process: a crash in one dataset cannot stop the others.
# Results are appended and finished runs are skipped, so a rerun continues where it stopped.
e1_status = {d: run("--exp", "E1", "--datasets", d) for d in READY}
print(e1_status)
"""),
    code('run("--exp", "LEAK")'),
    code('run("--exp", "E2")'),
    code('run("--exp", "E5")'),
    md("## 4. Tables, metrics and figures"),
    code('run("--summarize-only")'),
    code("""
import glob, pandas as pd
from IPython.display import display, Image
for f in sorted(glob.glob(f"{OUT}/tables/*.csv")) + sorted(glob.glob(f"{OUT}/measured/*.csv")):
    print("==", f)
    display(pd.read_csv(f).head(40))
for f in sorted(glob.glob(f"{OUT}/figures/*.png")):
    print(f)
    display(Image(f))
"""),
    code("""
# One archive to download from the Output tab.
import shutil
shutil.make_archive("/kaggle/working/nsiot_v4_results" if os.path.isdir("/kaggle") else "nsiot_v4_results",
                    "zip", OUT)
"""),
]

nb = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = os.path.join(ROOT, "nsiot_v4_kaggle.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, len(cells), "cells")
