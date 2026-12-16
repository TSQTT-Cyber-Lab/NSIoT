"""Copy the full Kaggle output of the paper's runs into results/ and refresh SHA256SUMS.txt.

Download nsiot_v4_results.zip (run 4, E1-E5) and/or nsiot_v6_results.zip (run 5, E6) from the
Output tab of the Kaggle notebooks, then run from the repository root:

  python tools/import_kaggle_outputs.py --run4 nsiot_v4_results.zip --run5 nsiot_v6_results.zip

Copied: manifests/ (split indices and their SHA-256), provenance.json, settings_log.json,
audit.json, measured/, tables/, *_runs.csv and rules.csv. Prediction files (preds_*.csv) are
large and are copied only with --with-preds.
Destination: results/run4_2026-12-15/kaggle_output/ and results/run5_2026-12-16/kaggle_output/.
"""
import argparse
import fnmatch
import hashlib
import os
import posixpath
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = {"run4": "results/run4_2026-12-15/kaggle_output", "run5": "results/run5_2026-12-16/kaggle_output"}
KEEP_DIRS = ("manifests/", "measured/", "tables/")
KEEP_FILES = ("provenance.json", "settings_log.json", "audit.json", "rules.csv", "*_runs.csv")
SKIP_DIRS = {".git", "__pycache__", "cache", "results_local", "tests/smoke_out", "tests/smoke_raw"}


def _root_prefix(names):
    """Folder inside the zip that holds settings_log.json (the run's OUT folder)."""
    hits = [n for n in names if posixpath.basename(n) == "settings_log.json"]
    if not hits:
        sys.exit("settings_log.json not found in the zip: is this a results zip of the notebook?")
    return posixpath.dirname(min(hits, key=len))


def _wanted(rel, with_preds):
    if rel.endswith("/"):
        return False
    if rel.startswith(KEEP_DIRS):
        return True
    base = posixpath.basename(rel)
    if "/" in rel:
        return False
    if with_preds and fnmatch.fnmatch(base, "preds_*.csv"):
        return True
    return any(fnmatch.fnmatch(base, p) for p in KEEP_FILES)


def import_zip(path, dest, with_preds):
    out = os.path.join(ROOT, dest)
    n = 0
    with zipfile.ZipFile(path) as z:
        prefix = _root_prefix(z.namelist())
        for info in z.infolist():
            name = info.filename
            if prefix and not name.startswith(prefix + "/"):
                continue
            rel = name[len(prefix) + 1:] if prefix else name
            if not _wanted(rel, with_preds):
                continue
            target = os.path.normpath(os.path.join(out, rel))
            if not target.startswith(os.path.normpath(out) + os.sep):
                continue                                   # refuse paths that leave the destination
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
    print(f"{path}: {n} files -> {dest}")
    if not os.path.isdir(os.path.join(out, "manifests")):
        print("  warning: no manifests/ folder in this zip")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_sums():
    rows = []
    for d, dirs, files in os.walk(ROOT):
        rel_d = os.path.relpath(d, ROOT).replace(os.sep, "/")
        dirs[:] = sorted(x for x in dirs if (x if rel_d == "." else f"{rel_d}/{x}") not in SKIP_DIRS and x not in SKIP_DIRS)
        for f in sorted(files):
            rel = f if rel_d == "." else f"{rel_d}/{f}"
            if rel == "SHA256SUMS.txt" or f.endswith((".pyc", ".zip")):
                continue
            rows.append(f"{sha256(os.path.join(d, f))}  {rel}")
    with open(os.path.join(ROOT, "SHA256SUMS.txt"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"SHA256SUMS.txt: {len(rows)} files")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run4", help="nsiot_v4_results.zip (E1-E5)")
    ap.add_argument("--run5", help="nsiot_v6_results.zip (E6)")
    ap.add_argument("--with-preds", action="store_true", help="also copy preds_*.csv (large)")
    ap.add_argument("--sums-only", action="store_true", help="only rewrite SHA256SUMS.txt")
    a = ap.parse_args()
    if not a.sums_only:
        if not (a.run4 or a.run5):
            ap.error("give --run4 and/or --run5")
        for key in ("run4", "run5"):
            if getattr(a, key):
                import_zip(getattr(a, key), DEST[key], a.with_preds)
    write_sums()


if __name__ == "__main__":
    main()
