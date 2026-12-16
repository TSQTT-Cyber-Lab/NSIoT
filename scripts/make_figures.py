"""Regenerate the result figures (Figs. 3-7) of the JSTIS v4 manuscript.

Every figure is drawn only from measured values:
  * data/measured/*.csv  - values already reported in Tables VI, X and XV of v4
  * --metrics DIR        - output of ids_metrics.py (metrics_summary.csv, per_class.csv)
  * --preds FILE ...     - prediction files (dataset, model, seed, y_true, y_pred)
When the input of a figure is missing, a labelled placeholder is written instead,
so that no figure ever shows invented numbers.

Usage:
  python scripts/make_figures.py                       # figures from measured tables
  python scripts/make_figures.py --metrics results/ --preds preds_*.csv
  python scripts/make_figures.py --measured kaggle_results/measured --metrics kaggle_results/metrics --preds kaggle_results/preds_E1.csv
"""
import argparse, csv, os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEASURED = os.path.join(ROOT, "data", "measured")   # overridden by --measured
DATASETS = ["TON_IoT", "Edge-IIoTset", "BoT-IoT", "IoT-23", "CICIoT2023"]
FAMILIES = ["Benign", "DoS", "Recon", "Exploit", "Malware", "Spoof"]
COLORS = {"MLP": "#8c8c8c", "Random Forest": "#6a9a3a", "XGBoost": "#1f5fa8",
          "LightGBM": "#4fa3d9", "FT-Transformer": "#c77c2e", "CG-Former": "#b8322a",
          "CG-Former + Lcons": "#e6847c", "MLP (log input)": "#555555",
          "XGBoost (log input)": "#1f5fa8"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def placeholder(path, title, nrows, ncols, row_labels, col_labels):
    fig, axs = plt.subplots(nrows, ncols, figsize=(1.45 * ncols + 0.6, 1.25 * nrows + 0.6), squeeze=False)
    for i in range(nrows):
        for j in range(ncols):
            a = axs[i, j]; a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_linestyle("--"); s.set_color("0.55")
            a.text(0.5, 0.5, "[TBF]", ha="center", va="center", color="firebrick", fontsize=9)
            if i == 0: a.set_title(col_labels[j], fontsize=8)
            if j == 0: a.set_ylabel(row_labels[i], fontsize=8)
    fig.suptitle(title, fontsize=8, color="0.3")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(path, dpi=300); plt.close(fig)


def fig3_e1(out, metrics):
    """E1 MCC, mean and 95% CI per model and dataset."""
    rows = []
    src = os.path.join(metrics, "metrics_summary.csv") if metrics else None
    if src and os.path.exists(src):
        rows = [dict(model=r["model"], dataset=r["dataset"], mean=r["mean"], ci95=r["ci95"], seeds=r["n_seeds"])
                for r in read(src) if r["metric"] == "MCC"]
    if not rows:
        rows = read(os.path.join(MEASURED, "e1_mcc.csv"))
    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.5), sharey=True)
    for a, d in zip(axs, DATASETS):
        for k, m in enumerate(models):
            r = next((r for r in rows if r["model"] == m and r["dataset"] == d), None)
            if r is None: continue
            mu, ci = float(r["mean"]), float(r["ci95"])
            a.errorbar(mu, k, xerr=ci, fmt="o", ms=3.2, color=COLORS.get(m, "k"), elinewidth=1, capsize=2,
                       mfc="white" if int(r["seeds"]) < 5 else COLORS.get(m, "k"))
        a.set_title(d, fontsize=8); a.grid(axis="x", lw=0.3, alpha=0.6)
        a.tick_params(axis="x", labelsize=6.5); a.set_xlabel("MCC", fontsize=7)
    axs[0].set_yticks(range(len(models)), [m.replace("Lcons", r"$\mathcal{L}_{cons}$") for m in models])
    axs[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_e1_mcc_ci.png"), dpi=300); plt.close(fig)


def fig4_confusion(out, preds):
    models = ["CG-Former", "XGBoost", "FT-Transformer"]
    path = os.path.join(out, "fig4_confusion.png")
    if not preds:
        placeholder(path, "Placeholder: generated from prediction files after the rerun",
                    3, 5, models, DATASETS); return False
    cms, labs = defaultdict(lambda: None), defaultdict(set)
    data = defaultdict(list)
    for f in preds:
        for r in read(f):
            data[(r["dataset"], r["model"])].append((r["y_true"], r["y_pred"]))
            labs[r["dataset"]].update([r["y_true"]])
    fig, axs = plt.subplots(3, 5, figsize=(7.4, 4.8), squeeze=False)
    for j, d in enumerate(DATASETS):
        L = [x for x in FAMILIES if x in labs[d]] + sorted(labs[d] - set(FAMILIES)); idx = {l: i for i, l in enumerate(L)}
        for i, m in enumerate(models):
            a = axs[i, j]; pairs = data.get((d, m))
            if not pairs:
                a.text(0.5, 0.5, "no data", ha="center", va="center", transform=a.transAxes); a.set_xticks([]); a.set_yticks([]); continue
            cm = np.zeros((len(L), len(L)))
            for t, p in pairs: cm[idx[t], idx[p]] += 1
            cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            a.imshow(cm, vmin=0, vmax=1, cmap="Blues")
            for u in range(len(L)):
                for v in range(len(L)):
                    a.text(v, u, f"{cm[u, v]:.2f}", ha="center", va="center", fontsize=4.5,
                           color="white" if cm[u, v] > 0.6 else "black")
            a.set_xticks(range(len(L)), [l[:3] for l in L], fontsize=5, rotation=90)
            a.set_yticks(range(len(L)), [l[:3] for l in L], fontsize=5)
            if i == 0: a.set_title(d, fontsize=7)
            if j == 0: a.set_ylabel(m, fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig); return True


def fig5_perclass(out, metrics):
    path = os.path.join(out, "fig5_perclass_fnr.png")
    src = os.path.join(metrics, "per_class.csv") if metrics else None
    if not (src and os.path.exists(src)):
        placeholder(path, "Placeholder: per-class FNR, XGBoost vs CG-Former, generated after the rerun",
                    1, 5, ["FNR$_k$"], DATASETS); return False
    rows = read(src)
    fig, axs = plt.subplots(1, 5, figsize=(7.4, 2.3), sharey=True)
    for a, d in zip(axs, DATASETS):
        fams = [f for f in FAMILIES if any(r["dataset"] == d and r["family"] == f for r in rows)]
        x = np.arange(len(fams))
        for k, m in enumerate(["XGBoost", "CG-Former"]):
            v, e = [], []
            for f in fams:
                r = next((r for r in rows if r["dataset"] == d and r["model"] == m and r["family"] == f), None)
                v.append(float(r["FNR_mean"]) if r else np.nan); e.append(float(r["recall_ci95"]) if r else 0)
            a.bar(x + (k - 0.5) * 0.38, v, 0.38, yerr=e, color=COLORS[m], label=m, error_kw=dict(lw=0.6, capsize=1.5))
        a.set_xticks(x, [f[:3] for f in fams], fontsize=6.5); a.set_title(d, fontsize=8)
        a.grid(axis="y", lw=0.3, alpha=0.6)
    axs[0].set_ylabel(r"FNR$_k$ = 1 − recall$_k$"); axs[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig); return True


def fig6_e2(out):
    src = os.path.join(MEASURED, "e2_transfer.csv")
    if not os.path.exists(src):
        print(f"fig6_e2: {src} not found (E2 did not run); figure skipped", flush=True); return False
    rows = read(src)
    models = ["XGBoost", "MLP", "CG-Former", "CG-Former + Lcons"]
    ood = [r for r in rows if r["source"] != r["target"]]
    ind = [r for r in rows if r["source"] == r["target"]]
    fig, a = plt.subplots(figsize=(6.2, 4.0))
    for k, m in enumerate(models):
        y = np.arange(len(ood)) + (k - 1.5) * 0.18
        a.errorbar([float(r[m]) for r in ood], y, xerr=[float(r[m + "_ci"]) for r in ood], fmt="o", ms=3,
                   color=COLORS[m], elinewidth=0.8, capsize=1.5,
                   label=m.replace("Lcons", r"$\mathcal{L}_{cons}$"))
    lo = min(float(r[m]) for r in ind for m in models); hi = max(float(r[m]) for r in ind for m in models)
    a.axvspan(lo, hi, color="0.85", zorder=0, label=f"in-domain range ({lo:.2f}–{hi:.2f})")
    a.axvline(0, color="k", lw=0.6)
    a.set_yticks(range(len(ood)), [f"{r['source']} → {r['target']}" for r in ood], fontsize=7)
    a.invert_yaxis(); a.set_xlabel("Attack-versus-benign MCC (mean ± 95% CI, three seeds)")
    a.set_xlim(-1.1, 1.05); a.grid(axis="x", lw=0.3, alpha=0.6)
    a.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_e2_transfer.png"), dpi=300); plt.close(fig)
    return True


def fig7_e5(out):
    src = os.path.join(MEASURED, "e5_noise.csv")
    if not os.path.exists(src):
        print(f"fig7_e5: {src} not found (E5 did not run); figure skipped", flush=True); return False
    rows = read(src)
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.6))
    for i, noise in enumerate(["label", "feature"]):
        for j, d in enumerate(["IoT-23", "CICIoT2023"]):
            a = axs[i, j]
            sub = [r for r in rows if r["noise"] == noise and r["dataset"] == d]
            for m in dict.fromkeys(r["model"] for r in sub):
                pts = sorted((float(r["level"]), float(r["mcc"])) for r in sub if r["model"] == m)
                ls = "--" if "log input" in m else "-"
                a.plot(*zip(*pts), ls, marker="o", ms=3, lw=1, color=COLORS.get(m, "k"),
                       label=m.replace("Lcons", r"$\mathcal{L}_{cons}$"))
            a.set_title(d, fontsize=8); a.grid(lw=0.3, alpha=0.6)
            a.set_xlabel(r"label noise $\eta$" if noise == "label" else r"feature noise $\sigma$")
            if j == 0: a.set_ylabel("Test MCC")
            a.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig7_e5_noise.png"), dpi=300); plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", help="output folder of ids_metrics.py")
    ap.add_argument("--preds", nargs="*", default=[], help="prediction CSV files")
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--measured", help="folder with e1_mcc.csv, e2_transfer.csv, e5_noise.csv "
                    "(default: data/measured, i.e. the v4 values)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    global MEASURED
    if a.measured:
        MEASURED = a.measured
    fig3_e1(a.out, a.metrics)
    c = fig4_confusion(a.out, a.preds)
    p = fig5_perclass(a.out, a.metrics)
    fig6_e2(a.out); fig7_e5(a.out)
    print("Figs. 3, 6, 7 from measured values;",
          "Fig. 4", "from predictions" if c else "placeholder", "; Fig. 5", "from per_class.csv" if p else "placeholder")


if __name__ == "__main__":
    main()
