"""Turn the per-run CSV files into the tables of v4 and the inputs of make_figures.py.

Writes to <out>/measured/ the four files in the exact format of data/measured/:
e1_mcc.csv, e2_transfer.csv, e5_noise.csv, faithfulness.csv; and to <out>/tables/ the
values for Tables IV, VI, IX, XI-XIV. Statistics: Friedman + Holm-corrected Wilcoxon + Cliff's delta.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan")
    return float(T975.get(len(v) - 1, 1.96) * v.std(ddof=1) / np.sqrt(len(v)))


def agg(df, by, col):
    g = df.groupby(by)[col]
    return g.mean().rename("mean").to_frame().join(g.apply(ci).rename("ci95")).join(g.count().rename("seeds"))


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None]).sum() - (a[:, None] < b[None]).sum()) / (len(a) * len(b)))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
    return adj


def friedman_block(e1):
    from scipy.stats import friedmanchisquare, wilcoxon
    tab = e1.groupby(["dataset", "model"])["mcc"].mean().unstack()
    n_seeds = e1.groupby(["dataset", "model"])["seed"].nunique().unstack()
    full = [m for m in tab.columns if tab[m].notna().all() and (n_seeds[m] == n_seeds.values.max()).all()]
    tab = tab[full]
    out = {"models": full, "datasets": list(tab.index)}
    if len(full) < 3 or len(tab) < 2:
        out["note"] = "not enough complete models/datasets"; return out
    ranks = tab.rank(axis=1, ascending=False)
    out["mean_rank"] = ranks.mean().round(2).to_dict()
    chi, p = friedmanchisquare(*[tab[m].to_numpy() for m in full])
    out["friedman_chi2"], out["friedman_p"] = float(chi), float(p)
    pairs, ps, deltas = [], [], []
    for a, b in itertools.combinations(full, 2):
        try:
            ps.append(float(wilcoxon(tab[a], tab[b]).pvalue))
        except ValueError:
            ps.append(1.0)
        pairs.append(f"{a} vs {b}"); deltas.append(cliffs_delta(tab[a], tab[b]))
    out["pairwise"] = [{"pair": pr, "wilcoxon_p": p_, "holm_p": float(h), "cliffs_delta": d}
                       for pr, p_, h, d in zip(pairs, ps, holm(ps), deltas)]
    return out


def run(out):
    m = os.path.join(out, "measured"); t = os.path.join(out, "tables")
    os.makedirs(m, exist_ok=True); os.makedirs(t, exist_ok=True)
    rd = lambda f: pd.read_csv(os.path.join(out, f)) if os.path.exists(os.path.join(out, f)) else None

    if os.path.exists(os.path.join(out, "audit.json")):
        a = json.load(open(os.path.join(out, "audit.json")))
        pd.DataFrame([{"dataset": x["dataset"], "raw": x["raw"], "duplicates_removed": x["duplicates_removed"],
                       "conflicts_removed": x["conflicts_removed"], "used": x["used_e1"], "K": x["K"],
                       "families_dropped": x["families_dropped_lt_min"]} for x in a]
                     ).to_csv(os.path.join(t, "table_IV_audit.csv"), index=False)

    e1 = rd("e1_runs.csv")
    if e1 is not None:
        s = agg(e1, ["model", "dataset"], "mcc").reset_index()
        s.to_csv(os.path.join(m, "e1_mcc.csv"), index=False,
                 columns=["model", "dataset", "mean", "ci95", "seeds"], float_format="%.3f")
        cal = e1.groupby("model").agg(T_mean=("T", "mean"), ece=("ece", "mean"), coverage=("coverage", "mean"),
                                      sel_err=("sel_err", "mean"), aurc=("aurc", "mean"),
                                      viol_base=("viol_base", "mean"))
        cal.to_csv(os.path.join(t, "table_IX_calibration.csv"), float_format="%.4f")
        e1.groupby(["dataset", "model"]).agg(T=("T", "mean"), tau_min=("tau", "min"), tau_max=("tau", "max")
                                             ).to_csv(os.path.join(t, "T_tau_per_dataset.csv"), float_format="%.4f")
        rows = []
        for (dset, model), g in e1.groupby(["dataset", "model"]):
            if model not in ("CG-Former", "CG-Former + Lcons", "XGBoost"):
                continue
            for var, col in (("base", "mcc"), ("projection", "mcc_proj")):
                rows.append({"dataset": dset, "model": model, "variant": var, "mcc": g[col].mean(),
                             "ci95": ci(g[col]), "violations": g["viol_base" if var == "base" else "viol_proj"].mean(),
                             "changed_by_projection": g["changed_by_proj"].mean(), "seeds": len(g)})
        pd.DataFrame(rows).to_csv(os.path.join(t, "table_XII_ablation.csv"), index=False, float_format="%.4f")
        e1.groupby("model").agg(tokens=("tokens", "max"), params=("params", "mean"),
                                latency_ms=("latency_ms", "mean"), train_s=("train_s", "mean"),
                                epochs=("epochs", "mean")).to_csv(os.path.join(t, "table_XIII_cost.csv"),
                                                                 float_format="%.4f")
        json.dump(friedman_block(e1), open(os.path.join(t, "stats_E1.json"), "w"), indent=1)

    r = rd("rules.csv")
    if r is not None:
        r[r["seed"] == r["seed"].min()].to_csv(os.path.join(t, "table_XI_rules_seed0.csv"), index=False)

    lk = rd("leakage_runs.csv")
    if lk is not None:
        g = lk.groupby("dataset").agg(mcc_naive=("mcc_naive", "mean"), test_rows_in_train=("test_rows_in_train", "mean"),
                                      seeds=("seed", "nunique"))
        if e1 is not None:
            g = g.join(e1[e1["model"] == "XGBoost"].groupby("dataset")["mcc"].mean().rename("mcc_dedup_E1"))
        g.to_csv(os.path.join(t, "table_XIV_leakage.csv"), float_format="%.4f")

    e2 = rd("e2_runs.csv")
    if e2 is not None:
        s = agg(e2, ["source", "target", "model"], "mcc").reset_index()
        wide = s.pivot_table(index=["source", "target"], columns="model", values="mean")
        wci = s.pivot_table(index=["source", "target"], columns="model", values="ci95")
        wci.columns = [f"{c}_ci" for c in wci.columns]
        models = ["XGBoost", "MLP", "CG-Former", "CG-Former + Lcons"]
        cols = [c for c in models if c in wide.columns]
        res = wide[cols].join(wci[[f"{c}_ci" for c in cols]]).reset_index()
        res["_d"] = res["source"] != res["target"]
        res = res.sort_values(["_d", "source", "target"]).drop(columns="_d")
        res.to_csv(os.path.join(m, "e2_transfer.csv"), index=False, float_format="%.3f")

    e5 = rd("e5_runs.csv")
    if e5 is not None:
        s = agg(e5, ["dataset", "noise", "level", "model"], "mcc").reset_index()
        s = s.rename(columns={"mean": "mcc"})
        s.to_csv(os.path.join(m, "e5_noise.csv"), index=False,
                 columns=["dataset", "noise", "level", "model", "mcc", "ci95", "seeds"], float_format="%.3f")

    f = rd("faithfulness_runs.csv")
    if f is not None:
        f.drop_duplicates("dataset", keep="last").to_csv(
            os.path.join(m, "faithfulness.csv"), index=False,
            columns=["dataset", "groups", "comp1", "rand1", "comp2", "rand2"], float_format="%.3f")
    print("summaries written to", m, "and", t)
