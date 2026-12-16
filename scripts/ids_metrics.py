"""IDS metrics required by the JSTIS review (Table VII, Table VIII, Fig. 3).

Input: one or more CSV files with columns
    dataset, model, seed, y_true, y_pred
y_true / y_pred are family names (Benign, DoS, Recon, Exploit, Malware, Spoof).
Use base predictions (no abstention) so that every test flow is counted once.

Definitions (match Section V-C of the revised manuscript):
    Binary view: a flow is "attack" if its family != Benign.
    FAR  = FP / (FP + TN)   benign flows predicted as any attack family
    DR   = TP / (TP + FN)   attack flows predicted as any attack family
    FNR  = FN / (TP + FN) = 1 - DR   attack flows predicted Benign (missed attacks)
    Per-class recall_k = correct_k / N_k ;  per-class FNR_k = 1 - recall_k
    MCC  = multi-class Matthews correlation (Gorodkin), macro-F1 over present families.

Output: metrics_summary.csv (mean and 95% t-CI over seeds), per_class.csv,
        and confusion_<dataset>.png (row-normalized, summed over seeds).

Usage: python ids_metrics.py preds1.csv [preds2.csv ...] --out results/
"""
import argparse, csv, math, os
from collections import defaultdict
import numpy as np

BENIGN = "Benign"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

def mcc_multiclass(cm):
    t = cm.sum(1); p = cm.sum(0); c = np.trace(cm); s = cm.sum()
    den = math.sqrt(max(s**2 - (p**2).sum(), 0) * max(s**2 - (t**2).sum(), 0))
    return 0.0 if den == 0 else (c * s - (t * p).sum()) / den

def macro_f1(cm):
    f = []
    for k in range(len(cm)):
        tp = cm[k, k]; fp = cm[:, k].sum() - tp; fn = cm[k, :].sum() - tp
        if cm[k, :].sum() == 0: continue
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))

def mean_ci(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2: return float(v.mean()), float("nan")
    return float(v.mean()), T975.get(n - 1, 1.96) * v.std(ddof=1) / math.sqrt(n)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv", nargs="+"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = defaultdict(lambda: ([], []))
    for f in a.csv:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                key = (r["dataset"], r["model"], int(r["seed"]))
                rows[key][0].append(r["y_true"]); rows[key][1].append(r["y_pred"])
    fams = {}
    for (d, m, s), (yt, yp) in rows.items():
        fams.setdefault(d, set()).update(yt)
    order = ["Benign", "DoS", "Recon", "Exploit", "Malware", "Spoof"]
    per = defaultdict(lambda: defaultdict(list)); pcl = defaultdict(lambda: defaultdict(list))
    cms = defaultdict(lambda: 0)
    for (d, m, s), (yt, yp) in sorted(rows.items()):
        labs = [x for x in order if x in fams[d]] + sorted(fams[d] - set(order))
        idx = {l: i for i, l in enumerate(labs)}
        cm = np.zeros((len(labs), len(labs)), int)
        for t, p in zip(yt, yp):
            if p not in idx: raise SystemExit(f"prediction {p!r} not a family of {d}")
            cm[idx[t], idx[p]] += 1
        cms[(d, m)] = cms[(d, m)] + cm
        b = idx.get(BENIGN)
        tn = cm[b, b] if b is not None else 0
        fp = cm[b, :].sum() - tn if b is not None else 0
        att = [i for i in range(len(labs)) if i != b]
        fn = cm[att, b].sum() if b is not None else 0
        tp = cm[att, :].sum() - fn
        M = per[(d, m)]
        M["MCC"].append(mcc_multiclass(cm)); M["macroF1"].append(macro_f1(cm))
        M["FAR"].append(fp / (fp + tn) if fp + tn else float("nan"))
        M["DR"].append(tp / (tp + fn) if tp + fn else float("nan"))
        M["FNR"].append(fn / (tp + fn) if tp + fn else float("nan"))
        M["FN"].append(fn)
        for i, l in enumerate(labs):
            n = cm[i, :].sum()
            if n: pcl[(d, m)][l].append(cm[i, i] / n)
    with open(os.path.join(a.out, "metrics_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["dataset", "model", "n_seeds", "metric", "mean", "ci95"])
        for (d, m), M in sorted(per.items()):
            for k, v in M.items():
                mu, ci = mean_ci(v); w.writerow([d, m, len(v), k, f"{mu:.4f}", f"{ci:.4f}"])
    with open(os.path.join(a.out, "per_class.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["dataset", "model", "family", "recall_mean", "recall_ci95", "FNR_mean"])
        for (d, m), C in sorted(pcl.items()):
            for l, v in C.items():
                mu, ci = mean_ci(v); w.writerow([d, m, l, f"{mu:.4f}", f"{ci:.4f}", f"{1-mu:.4f}"])
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: confusion figures skipped"); return
    for d in sorted(fams):
        models = sorted(m for (dd, m) in cms if dd == d)
        labs = [x for x in order if x in fams[d]] + sorted(fams[d] - set(order))
        fig, axs = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.0), squeeze=False)
        for ax, m in zip(axs[0], models):
            cm = cms[(d, m)].astype(float); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
            for i in range(len(labs)):
                for j in range(len(labs)):
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.6 else "black")
            ax.set_xticks(range(len(labs)), labs, rotation=45, fontsize=7)
            ax.set_yticks(range(len(labs)), labs, fontsize=7)
            ax.set_title(m, fontsize=8); ax.set_xlabel("Predicted", fontsize=7); ax.set_ylabel("True", fontsize=7)
        fig.suptitle(f"{d}: row-normalized confusion matrix, summed over seeds", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"confusion_{d}.png"), dpi=300); plt.close(fig)
    print("written to", a.out)

if __name__ == "__main__":
    main()
