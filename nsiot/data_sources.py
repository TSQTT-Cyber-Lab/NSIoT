"""Locate or download the raw files and record their provenance (URL, time, SHA-256).

Order of sources for each dataset:
  1. a local folder given with --data-root (files copied there by hand);
  2. Kaggle inputs under /kaggle/input (any attached dataset whose file names match);
  3. download: Hugging Face at the pinned revision of Table XVIII, or Stratosphere for IoT-23.
The source actually used is written to provenance.json, because a Kaggle mirror is not
guaranteed to hold the same bytes as the pinned Hugging Face file.
"""
import glob
import hashlib
import json
import os
import time
import urllib.request

from .config import SOURCES


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _record(prov, dataset, path, origin, url=None, revision=None):
    prov.setdefault(dataset, []).append({
        "path": path, "origin": origin, "url": url, "revision": revision,
        "accessed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bytes": os.path.getsize(path), "sha256": sha256(path)})


def _glob_any(roots, patterns):
    out = []
    for r in roots:
        if r and os.path.isdir(r):
            for p in patterns:
                out += glob.glob(os.path.join(r, p), recursive=True)
    return sorted(set(out))


def _resolve_revision(api, repo, short):
    """Return the full commit SHA that starts with `short`, or raise."""
    try:
        info = api.dataset_info(repo, revision=short)
        if info.sha and info.sha.startswith(short):
            return info.sha
    except Exception:
        pass
    for c in api.list_repo_commits(repo, repo_type="dataset"):
        if c.commit_id.startswith(short):
            return c.commit_id
    raise RuntimeError(f"{repo}: no commit starts with {short}; the pinned revision is gone")


def _hf_download(dataset, spec, cache, prov):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    rev = _resolve_revision(api, spec["hf_repo"], spec["revision"])
    if "files" in spec:
        files = spec["files"]
    else:
        files = [f for f in api.list_repo_files(spec["hf_repo"], repo_type="dataset", revision=rev)
                 if f.startswith(spec["prefix"]) and f.endswith(".csv")]
    paths = []
    for f in files:
        p = hf_hub_download(spec["hf_repo"], f, repo_type="dataset", revision=rev, cache_dir=cache)
        paths.append(p)
        _record(prov, dataset, p, "huggingface",
                f"https://huggingface.co/datasets/{spec['hf_repo']}/blob/{rev}/{f}", rev)
    return paths


def _iot23_download(spec, cache, prov):
    paths = []
    os.makedirs(cache, exist_ok=True)
    for sc in spec["scenarios"]:
        url = f"{spec['base_url']}{sc}/bro/conn.log.labeled"
        dst = os.path.join(cache, f"{sc}.conn.log.labeled")
        if not os.path.exists(dst):
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, dst + ".part")
            os.replace(dst + ".part", dst)
        paths.append(dst)
        _record(prov, "IoT-23", dst, "stratosphere", url, None)
    return paths


def locate(dataset, data_root=None, cache="cache", allow_download=True, prov=None):
    """Return the list of raw file paths for `dataset`."""
    prov = {} if prov is None else prov
    spec = SOURCES[dataset]
    roots = [os.path.join(data_root, dataset) if data_root else None, data_root, "/kaggle/input"]
    if dataset == "IoT-23":
        found = _glob_any(roots, spec["kaggle_glob"])
        wanted = [p for p in found if any(sc in p for sc in spec["scenarios"])]
        if len(wanted) >= len(spec["scenarios"]):
            for p in wanted:
                _record(prov, dataset, p, "local/kaggle-input")
            return wanted
    elif dataset == "CICIoT2023":
        found = [p for p in _glob_any(roots, spec["kaggle_glob"])
                 if "MERGED" not in p.upper()]
        if found:
            for p in found:
                _record(prov, dataset, p, "local/kaggle-input")
            return found
    else:
        found = _glob_any(roots, spec["kaggle_glob"])
        if found:
            _record(prov, dataset, found[0], "local/kaggle-input")
            return found[:1]
    if not allow_download:
        raise FileNotFoundError(f"{dataset}: no local file and downloads are off")
    if dataset == "IoT-23":
        return _iot23_download(spec, os.path.join(cache, "iot23"), prov)
    return _hf_download(dataset, spec, os.path.join(cache, "hf"), prov)


def save_provenance(prov, path):
    with open(path, "w") as fh:
        json.dump(prov, fh, indent=1)
