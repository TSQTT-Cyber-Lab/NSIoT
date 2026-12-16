"""Print the v6 control runs compactly, so the Kaggle log alone holds every number.

Reads OUT/e1_runs.csv and OUT/preds_E1.csv (base predictions, no abstention).
FAR, FNR and per-class recall follow scripts/ids_metrics.py (Section V-C).
Usage: python scripts/extra_report.py results_v6
"""
import sys
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
ORDER = ["Benign", "DoS", "Recon", "Exploit", "Malware", "Spoof"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)

runs = pd.read_csv(f"{OUT}/e1_runs.csv")
print("=" * 30, "PER-RUN ROWS", "=" * 30)
cols = ["dataset", "model", "seed", "mcc", "macroF1", "ece", "coverage", "aurc", "latency_ms",
        "train_s", "epochs", "stop", "params", "tokens", "n_train", "n_test"]
print(runs[[c for c in cols if c in runs.columns]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("=" * 30, "MEAN (SD) OVER SEEDS", "=" * 30)
num = ["mcc", "macroF1", "ece", "coverage", "aurc", "latency_ms", "train_s", "epochs", "params", "tokens"]
g = runs.groupby(["dataset", "model"])
agg = g[num].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg["n"] = g.size()
agg["stops"] = g["stop"].apply(lambda s: ",".join(f"{k}:{v}" for k, v in s.value_counts().items()))
print(agg.to_string(float_format=lambda x: f"{x:.4f}"))

print("=" * 30, "IDS METRICS AND PER-CLASS RECALL (mean over seeds)", "=" * 30)
pr = pd.read_csv(f"{OUT}/preds_E1.csv")
rows = []
for (d, m, s), x in pr.groupby(["dataset", "model", "seed"]):
    yt, yp = x["y_true"].to_numpy(), x["y_pred"].to_numpy()
    ben = yt == "Benign"; att = ~ben
    r = {"dataset": d, "model": m, "seed": s,
         "FAR": ((yp != "Benign") & ben).sum() / ben.sum() if ben.sum() else np.nan,
         "FNR": ((yp == "Benign") & att).sum() / att.sum() if att.sum() else np.nan,
         "FN": int(((yp == "Benign") & att).sum())}
    for f in ORDER:
        k = yt == f
        if k.sum():
            r["rec_" + f] = (yp[k] == f).mean()
    rows.append(r)
ids = pd.DataFrame(rows)
print(ids.groupby(["dataset", "model"]).mean(numeric_only=True).drop(columns="seed")
      .to_string(float_format=lambda x: f"{x:.4f}"))
print("--- per seed ---")
print(ids.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
ids.to_csv(f"{OUT}/extra_ids_per_seed.csv", index=False)
agg.to_csv(f"{OUT}/extra_summary.csv")
