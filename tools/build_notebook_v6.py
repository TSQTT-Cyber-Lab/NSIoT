"""Build nsiot_v6_controls.ipynb: the two v6 control experiments on the E1 splits.

  XGBoost (class-weighted): XGBoost with the same Eq. (4) sqrt class weights as the neural models.
  FT-Transformer (d=64):    FT-Transformer at CG-Former's width (d=64, ff=128, 4 heads, 2 layers),
                            without the 150-s cap (2400-s safety ceiling, reported per run).
  XGBoost:                  unweighted, rerun only to check that the splits match run 4.
Same code, seeds, sampling and protocol as run 4.  python tools/build_notebook_v6.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["nsiot/__init__.py", "nsiot/config.py", "nsiot/data_sources.py", "nsiot/adapters.py",
         "nsiot/pipeline.py", "nsiot/rules.py", "nsiot/models.py", "nsiot/calibrate.py",
         "nsiot/experiments.py", "nsiot/summarize.py", "run_all.py",
         "scripts/ids_metrics.py", "scripts/make_figures.py", "scripts/extra_report.py"]


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": t.strip("\n").splitlines(True)}


cells = [md("""
# NSIoT v6: control experiments for the JSTIS revision

Two controls requested after review, run on the same E1 splits (5 datasets × 5 seeds) as run 4:
1. **XGBoost (class-weighted)**: same sqrt class weights (Eq. 4) as the neural models.
2. **FT-Transformer (d=64)**: same width as CG-Former, no 150-s cap (2400-s safety ceiling).

Plain XGBoost is rerun as a check that the splits match run 4. **No number is pre-filled.**
Accelerator: None (CPU). Internet: On.
"""),
         code("""
import os, sys
WORK = "/kaggle/working/nsiot_v6" if os.path.isdir("/kaggle") else os.path.abspath("nsiot_v6")
for d in ("nsiot", "scripts"):
    os.makedirs(os.path.join(WORK, d), exist_ok=True)
os.chdir(WORK); print(WORK)
"""),
         code("""
%pip install -q huggingface_hub
import torch, xgboost, lightgbm, sklearn, pandas, numpy
print(torch.__version__, xgboost.__version__, lightgbm.__version__, sklearn.__version__, pandas.__version__, numpy.__version__)
""")]
for rel in FILES:
    cells.append(code(f"%%writefile {rel}\n" + open(os.path.join(ROOT, rel), encoding="utf-8").read()))
cells += [code("""
import subprocess, sys, json, time
OUT = "results_v6"
COMMON = ["--out", OUT, "--cache", "data_cache"]
def run(*args):
    cmd = [sys.executable, "-u", "-X", "faulthandler", "run_all.py", *args, *COMMON]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    print(f"EXIT CODE {rc} after {time.time()-t0:.0f} s", flush=True)
    return rc
DATASETS = ["TON_IoT", "Edge-IIoTset", "BoT-IoT", "IoT-23", "CICIoT2023"]
prep_status = {d: run("--prepare-only", "--datasets", d) for d in DATASETS}
os.makedirs(OUT, exist_ok=True)
json.dump(prep_status, open(os.path.join(OUT, "prep_status.json"), "w"), indent=1)
READY = [d for d in DATASETS if prep_status[d] == 0]
print("prep_status", prep_status, "ready:", READY)
"""),
          code("""
# Trees first (fast), so they are saved even if the session ends during the Transformer runs.
xgb_status = {d: run("--exp", "E1", "--datasets", d, "--models", "XGBoost", "XGBoost (class-weighted)") for d in READY}
print("xgb_status", xgb_status)
"""),
          code("""
ft_status = {d: run("--exp", "E1", "--datasets", d, "--models", "FT-Transformer (d=64)") for d in READY}
print("ft_status", ft_status)
"""),
          code('subprocess.run([sys.executable, "scripts/extra_report.py", OUT])'),
          code("""
import shutil
shutil.make_archive("/kaggle/working/nsiot_v6_results" if os.path.isdir("/kaggle") else "nsiot_v6_results", "zip", OUT)
""")]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
out = os.path.join(ROOT, "nsiot_v6_controls.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print(out)
