"""Steps (iii)-(iv) of Section III-A, splits with manifests, and the train-only preprocessing of Eq. (1)."""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import FAMILIES


def stage(msg):
    """Progress line with peak memory, flushed at once so a killed run still shows where it stopped."""
    try:
        import resource
        mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        msg += f"  [peak RAM {mb:,.0f} MB]"
    except Exception:
        pass
    print("   ", msg, flush=True)


def clean(a, cfg, log):
    """Map, de-duplicate, drop conflicts, keep families with >= min rows. Returns a frame
    holding features, predicates (prefixed _p_), _native, _family and, if present, E2 columns (_e2_)."""
    df = a.X.copy()
    for c in a.pred.columns:
        df["_p_" + c] = a.pred[c].to_numpy()
    if a.e2 is not None:
        for c in a.e2.columns:
            df["_e2_" + c] = a.e2[c].to_numpy()
    df["_native"] = a.native.to_numpy()
    df["_family"] = a.family.to_numpy()
    unmapped = df.loc[df["_family"].isna(), "_native"].value_counts().to_dict()
    df = df[df["_family"].notna()]
    feat = list(a.X.columns)
    n0 = len(df)
    # One 64-bit hash per feature row instead of a groupby over every feature column:
    # same result (equal rows -> equal hash), a fraction of the memory on wide data.
    stage(f"{a.name}: hashing {n0} rows x {len(feat)} features")
    key = pd.util.hash_pandas_object(df[feat], index=False).to_numpy()
    df = df.assign(_rowkey=key)
    df = df.drop_duplicates(subset=["_rowkey", "_family"])
    dup = n0 - len(df)
    nfam = df.groupby("_rowkey")["_family"].transform("nunique")
    conflicts = int((nfam > 1).sum())
    df = df[nfam == 1].drop(columns="_rowkey")
    stage(f"{a.name}: {dup} duplicates, {conflicts} conflicting rows removed")
    counts = df["_family"].value_counts()
    keep = [f for f in FAMILIES if counts.get(f, 0) >= cfg["min_family_rows"]]
    dropped_fam = {f: int(counts.get(f, 0)) for f in FAMILIES if f in counts and f not in keep}
    df = df[df["_family"].isin(keep)]
    if len(keep) < 2:
        raise RuntimeError(f"{a.name}: fewer than two families left ({keep})")
    log.update({"dataset": a.name, "raw": a.raw_rows, "unmapped_native": unmapped,
                "duplicates_removed": int(dup), "conflicts_removed": conflicts,
                "after_clean": int(len(df)), "families_kept": keep, "families_dropped_lt_min": dropped_fam,
                "native_counts_after_clean": df["_native"].value_counts().to_dict()})
    return df.reset_index(drop=True), feat


def cap_groups(df, col, cap, seed):
    """Keep at most `cap` rows of each value of `col`, chosen with a fixed seed."""
    sh = df.sample(frac=1.0, random_state=seed)
    return sh[sh.groupby(col).cumcount().to_numpy() < cap].sort_index()


def class_cap(df, cap, seed):
    return cap_groups(df, "_native", cap, seed).reset_index(drop=True)


def row_cap(df, n, seed, by="_family"):
    """Stratified (by family) subsample to at most n rows; small families are kept whole when possible."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    idx, _ = train_test_split(np.arange(len(df)), train_size=n, random_state=seed, stratify=df[by])
    return df.iloc[np.sort(idx)].reset_index(drop=True)


def split(df, seed, frac=(0.6, 0.2, 0.2)):
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, train_size=frac[0], random_state=seed, stratify=df["_family"])
    va, te = train_test_split(rest, train_size=frac[1] / (frac[1] + frac[2]), random_state=seed,
                              stratify=df["_family"].iloc[rest])
    return np.sort(tr), np.sort(va), np.sort(te)


def manifest(path, dataset, seed, parts):
    out = {"dataset": dataset, "seed": seed}
    for k, v in parts.items():
        b = np.asarray(v, np.int64).tobytes()
        out[k] = {"n": int(len(v)), "sha256": hashlib.sha256(b).hexdigest()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path.replace(".json", ".npz"), **{k: np.asarray(v, np.int64) for k, v in parts.items()})
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


class Preprocessor:
    """Eq. (1): signed log + standardization for numeric features; top-L levels + 'unseen' for
    categorical features. Every statistic is fitted on the training partition only."""

    def __init__(self, num, cat, max_levels=50):
        self.num, self.cat, self.L = list(num), list(cat), max_levels

    def fit(self, df):
        x = self._slog(df[self.num].to_numpy(float)) if self.num else np.zeros((len(df), 0))
        self.mu, self.sd = x.mean(0), x.std(0)
        self.sd[self.sd == 0] = 1.0
        self.levels = {}
        for c in self.cat:
            top = df[c].astype(str).value_counts().index[: self.L]
            self.levels[c] = {v: i + 1 for i, v in enumerate(top)}      # 0 = unseen
        return self

    @staticmethod
    def _slog(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def transform(self, df):
        xn = (self._slog(df[self.num].to_numpy(float)) - self.mu) / self.sd if self.num else np.zeros((len(df), 0))
        xc = np.stack([df[c].astype(str).map(self.levels[c]).fillna(0).astype(int).to_numpy()
                       for c in self.cat], 1) if self.cat else np.zeros((len(df), 0), int)
        return xn.astype(np.float32), xc.astype(np.int64)

    def cardinalities(self):
        return [len(self.levels[c]) + 1 for c in self.cat]


def raw_numeric(df, num):
    """Raw numeric values (no log, no scaling). v4: the tree models read raw values."""
    return df[num].to_numpy(np.float32) if num else np.zeros((len(df), 0), np.float32)


def tree_matrix(xnum, xc):
    """Tree input: numeric block (raw, or signed-log for the E5 control) + categorical codes."""
    return np.hstack([xnum, xc.astype(np.float32)])


def encode_labels(y, families):
    m = {f: i for i, f in enumerate(families)}
    return np.array([m[v] for v in y], np.int64)
