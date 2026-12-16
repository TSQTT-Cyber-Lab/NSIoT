"""E1-E5, duplicate-leakage control and faithfulness (Section V-D).

Every run appends to CSV files in --out, so an interrupted Kaggle session can resume:
a (dataset, model, seed) row already present is not retrained.
"""
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch

from . import adapters, calibrate as C, models as M, pipeline as P, rules as R
from .config import E1_MODELS, FAMILIES, GROUPS
from .data_sources import locate

NEURAL = {"MLP", "FT-Transformer", "CG-Former", "CG-Former + Lcons", "MLP (log input)", "FT-Transformer (d=64)"}
TREES = {"Random Forest", "XGBoost", "LightGBM", "XGBoost (log input)", "XGBoost (class-weighted)"}
# v6 control experiments (reviewer confounds): same splits, seeds and metrics as E1
EXTRA_MODELS = ["XGBoost (class-weighted)", "FT-Transformer (d=64)"]


# ------------------------------------------------------------------ io helpers
def append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        # align to the existing header: rows from tree models carry fewer log keys
        cols = list(pd.read_csv(path, nrows=0).columns)
        extra = [c for c in df.columns if c not in cols]
        if extra:  # new keys: rewrite the file with the union of columns
            old = pd.read_csv(path)
            pd.concat([old, df], ignore_index=True).to_csv(path, index=False)
            return
        df.reindex(columns=cols).to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def done_keys(path, cols):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    return set(map(tuple, d[cols].astype(str).to_numpy()))


# ------------------------------------------------------------------ data preparation
class Prepared:
    pass


def _prep_cache_path(dataset, cfg, args):
    keys = ("class_cap", "e1_rows", "cap_seed", "min_family_rows")
    tag = "_".join(str(cfg.get(k)) for k in keys)
    return os.path.join(args.out, "prep_cache", f"{dataset}_{tag}.pkl")


def prepare(dataset, cfg, args, prov, audit):
    """Adapter + cleaning + caps for one dataset. The result is cached under <out>/prep_cache,
    so each experiment cell (and a resumed session) reuses it instead of redoing it."""
    import pickle
    cache = _prep_cache_path(dataset, cfg, args)
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            p, log, pv = pickle.load(fh)
        audit.append(log)
        prov.update(pv)
        P.stage(f"{dataset}: loaded prepared data from {cache}")
        return p
    pv = {}
    paths = locate(dataset, args.data_root, args.cache, not args.no_download, pv)
    prov.update(pv)
    P.stage(f"{dataset}: reading {len(paths)} file(s)")
    a = adapters.ADAPTERS[dataset](paths, cfg)
    P.stage(f"{dataset}: adapter done, {a.raw_rows} raw rows, {a.X.shape[1]} features")
    log = {}
    leak = [c for c in a.X.columns if c.lower() in ("label", "type", "attack", "category", "subcategory",
                                                    "attack_label", "attack_type", "detailed-label")]
    if leak:
        raise RuntimeError(f"{dataset}: target column(s) left among features: {leak}")
    clean, feat = P.clean(a, cfg, log)
    capped = P.class_cap(clean, cfg["class_cap"], cfg["cap_seed"])
    e1 = P.row_cap(capped, cfg["e1_rows"], cfg["cap_seed"])
    log.update({"after_class_cap": int(len(capped)), "used_e1": int(len(e1)),
                "K": int(e1["_family"].nunique()),
                "family_counts_e1": e1["_family"].value_counts().to_dict(),
                "groups": sorted(set(a.groups[c] for c in feat)), "n_features": len(feat),
                "notes": a.notes})
    audit.append(log)
    p = Prepared()
    p.name, p.adapted, p.capped, p.df, p.feat = dataset, a, capped, e1, feat
    p.cat = [c for c in feat if c in a.cats]
    p.num = [c for c in feat if c not in a.cats]
    p.groups, p.flow = a.groups, a.flow
    p.families = [f for f in FAMILIES if f in set(e1["_family"])]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump((p, log, pv), fh, protocol=pickle.HIGHEST_PROTOCOL)
    P.stage(f"{dataset}: prepared, {len(e1)} rows used, K={log['K']}")
    return p


def group_index(num, cat, groups):
    order = [g for g in GROUPS if any(groups.get(c) == g for c in num + cat)]
    gn = [[i for i, c in enumerate(num) if groups.get(c) == g] for g in order]
    gc = [[i for i, c in enumerate(cat) if groups.get(c) == g] for g in order]
    return order, gn, gc


def predicates(df):
    cols = [c for c in df.columns if c.startswith("_p_")]
    return pd.DataFrame({c[3:]: df[c].astype(bool).to_numpy() for c in cols})


def make_split(df, num, cat, groups, families, parts, cfg):
    tr = parts["train"]
    pre = P.Preprocessor(num, cat, cfg["max_cat_levels"]).fit(df.iloc[tr])
    d = {}
    for k in ("train", "val", "test"):
        sub = df.iloc[parts[k]]
        s = {"train": "tr", "val": "va", "test": "te"}[k]
        d["xn_" + s], d["xc_" + s] = pre.transform(sub)
        d["raw_" + s] = P.raw_numeric(sub, num)
        d["y_" + s] = P.encode_labels(sub["_family"], families)
        d["pred_" + s] = predicates(sub)
    order, gn, gc = group_index(num, cat, groups)
    info = {"n_num": len(num), "cards": pre.cardinalities(), "groups_num": gn, "groups_cat": gc,
            "group_names": order}
    return d, info, pre


# ------------------------------------------------------------------ fit + evaluate one model
def fit_predict(name, d, info, K, cfg, seed, accepted, flow):
    """Returns logits on val/test, a train log, and a callable for the latency measurement."""
    if name in NEURAL:
        base = "MLP" if name.startswith("MLP") else ("CG-Former" if name.startswith("CG-Former") else
                                                     ("FT-Transformer" if name.startswith("FT-Transformer") else name))
        lam = cfg["lambda_cons"] if name == "CG-Former + Lcons" else 0.0
        act, exc = R.body_matrix(d["pred_tr"], flow, accepted, K)
        mcfg = cfg
        if name == "FT-Transformer (d=64)":      # same width as CG-Former, no 150-s cap (safety ceiling only)
            mcfg = dict(cfg, ftt=dict(cfg["ftt"], d=cfg["cg"]["d"], ff=cfg["cg"]["ff"], heads=cfg["cg"]["heads"],
                                      layers=cfg["cg"]["layers"]),
                        wall_clock_s=cfg["ftt64_wall_clock_s"])
        model, log = M.train_neural(base, info, d, K, mcfg, seed, lam, act, exc)
        lv = M.predict_logits(model, d["xn_va"], d["xc_va"])
        lt = M.predict_logits(model, d["xn_te"], d["xc_te"])
        n = cfg["latency_rows"]
        run = lambda: M.predict_logits(model, d["xn_te"][:n], d["xc_te"][:n], bs=n)
        log["tokens"] = (len(info["group_names"]) + 1) if base == "CG-Former" else (
            info["n_num"] + len(info["cards"]) + 1 if base == "FT-Transformer" else 0)
        return lv, lt, log, run, model
    use_log = name.endswith("(log input)")
    Xtr = P.tree_matrix(d["xn_tr"] if use_log else d["raw_tr"], d["xc_tr"])
    Xva = P.tree_matrix(d["xn_va"] if use_log else d["raw_va"], d["xc_va"])
    Xte = P.tree_matrix(d["xn_te"] if use_log else d["raw_te"], d["xc_te"])
    weighted = name.endswith("(class-weighted)")
    base = name.replace(" (log input)", "").replace(" (class-weighted)", "")
    sw = M.class_weights(d["y_tr"], K).numpy()[d["y_tr"]] if weighted else None   # same Eq. (4) weights as the neural models
    m, log = M.train_tree(base, Xtr, d["y_tr"], Xva, d["y_va"], K, cfg, seed, sample_weight=sw)
    eps = 1e-7
    lv = np.log(np.clip(M.tree_proba(m, Xva, K), eps, 1))
    lt = np.log(np.clip(M.tree_proba(m, Xte, K), eps, 1))
    n = cfg["latency_rows"]
    run = lambda: m.predict_proba(Xte[:n])
    log["tokens"] = 0
    return lv, lt, log, run, m


def latency_ms(run, cfg):
    torch.set_num_threads(cfg["threads"])
    best = float("inf")
    for _ in range(cfg["latency_passes"]):
        t0 = time.perf_counter(); run(); best = min(best, time.perf_counter() - t0)
    return 1000.0 * best / cfg["latency_rows"]


def evaluate(lv, lt, d, mask_va, mask_te, K, cfg):
    T = C.fit_temperature(lv, d["y_va"])
    pv, pt = C.probs(lv, T), C.probs(lt, T)
    base = pt.argmax(1)
    qv, qt = R.project(pv, mask_va), R.project(pt, mask_te)
    conf_v = np.where(np.isnan(qv).any(1), np.nan, np.nan_to_num(qv).max(1))
    conf_t = np.where(np.isnan(qt).any(1), np.nan, np.nan_to_num(qt).max(1))
    proj_v = np.where(np.isnan(conf_v), pv.argmax(1), np.nan_to_num(qv).argmax(1))
    proj_t = np.where(np.isnan(conf_t), base, np.nan_to_num(qt).argmax(1))
    tau = C.choose_tau(conf_v, proj_v == d["y_va"], cfg["sel_err"])
    correct_t = proj_t == d["y_te"]
    cov, se = C.selective(conf_t, correct_t, tau)
    yt = d["y_te"]
    return {
        "K": K, "mcc": M.mcc(yt, base, K), "mcc_proj": M.mcc(yt, proj_t, K),
        "macroF1": macro_f1(yt, base, K), "T": T, "ece": C.ece(pt, yt, cfg["ece_bins"]),
        "tau": tau, "coverage": cov, "sel_err": se, "aurc": C.aurc(conf_t, correct_t),
        "viol_base": R.violations(base, mask_te), "viol_proj": R.violations(proj_t, mask_te),
        "changed_by_proj": float((proj_t != base).mean()), "empty_gamma": float(np.isnan(conf_t).mean()),
    }, base, proj_t, pt


def macro_f1(y, p, K):
    f = []
    for k in range(K):
        tp = ((y == k) & (p == k)).sum(); fp = ((y != k) & (p == k)).sum(); fn = ((y == k) & (p != k)).sum()
        if (y == k).sum():
            f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


# ------------------------------------------------------------------ E1 / E3 / E4 / faithfulness
def run_e1(prep, cfg, args, out):
    runs_csv = os.path.join(out, "e1_runs.csv")
    done = done_keys(runs_csv, ["dataset", "model", "seed"])
    models = args.models or E1_MODELS
    for seed in cfg["seeds"]:
        parts = dict(zip(("train", "val", "test"), P.split(prep.df, seed, cfg["split"])))
        P.manifest(os.path.join(out, "manifests", f"{prep.name}_seed{seed}.json"), prep.name, seed, parts)
        d, info, pre = make_split(prep.df, prep.num, prep.cat, prep.groups, prep.families, parts, cfg)
        K = len(prep.families)
        ytr_names = prep.df["_family"].iloc[parts["train"]].to_numpy()
        accepted, rep = R.validate(d["pred_tr"], ytr_names, prep.families, prep.flow,
                                   cfg["rule_support"], cfg["rule_conf"])
        if not done_keys(os.path.join(out, "rules.csv"), ["dataset", "seed"]) & {(prep.name, str(seed))}:
            append_csv(os.path.join(out, "rules.csv"),
                       [dict(dataset=prep.name, seed=seed, flow_level=prep.flow, **r) for r in rep])
        mva = R.feasible_mask(d["pred_va"], prep.flow, accepted, K)
        mte = R.feasible_mask(d["pred_te"], prep.flow, accepted, K)
        for name in models:
            if (prep.name, name, str(seed)) in done:
                continue
            print(f"[E1] {prep.name} seed={seed} {name}", flush=True)
            lv, lt, log, run, model = fit_predict(name, d, info, K, cfg, seed, accepted, prep.flow)
            met, base, proj, pt = evaluate(lv, lt, d, mva, mte, K, cfg)
            lat = latency_ms(run, cfg)
            yt = np.array(prep.families)[d["y_te"]]
            append_csv(os.path.join(out, "preds_E1.csv"),
                       [{"dataset": prep.name, "model": name, "seed": seed, "y_true": a, "y_pred": b}
                        for a, b in zip(yt, np.array(prep.families)[base])])
            append_csv(os.path.join(out, "preds_E3_projected.csv"),
                       [{"dataset": prep.name, "model": name + " + projection", "seed": seed,
                         "y_true": a, "y_pred": b} for a, b in zip(yt, np.array(prep.families)[proj])])
            append_csv(runs_csv, [dict(dataset=prep.name, model=name, seed=seed, n_train=len(parts["train"]),
                                       n_test=len(parts["test"]), rules_accepted="|".join(accepted),
                                       latency_ms=lat, **met,
                                       **{k: v for k, v in log.items() if k in
                                          ("epochs", "stop", "val_mcc", "train_s", "params", "tokens")})])
            if name == "CG-Former + Lcons" and seed == cfg["faith_seed"]:
                faithfulness(prep, model, d, info, met["T"], cfg, out, seed)


def faithfulness(prep, model, d, info, T, cfg, out, seed):
    n = min(cfg["faith_rows"], len(d["y_te"]))
    xn = torch.tensor(d["xn_te"][:n]); xc = torch.tensor(d["xc_te"][:n])
    model.eval()
    tok = model.tokens(xn, xc).detach().requires_grad_(True)
    p = (model.forward_tokens(tok) / T).softmax(1)
    yhat = p.argmax(1)
    p[torch.arange(n), yhat].sum().backward()
    attr = (tok.grad * tok).sum(-1).detach().numpy()             # (n, M)
    p0 = p[torch.arange(n), yhat].detach().numpy()
    Mg = attr.shape[1]
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def prob_after(drop):                                         # drop: (n, Mg) bool
        a, b = xn.clone(), xc.clone()
        for m in range(Mg):
            rows = torch.tensor(drop[:, m])
            if info["groups_num"][m]:
                a[rows.nonzero().flatten()[:, None], torch.tensor(info["groups_num"][m])] = 0.0
            if info["groups_cat"][m]:
                b[rows.nonzero().flatten()[:, None], torch.tensor(info["groups_cat"][m])] = 0
        q = (model(a, b) / T).softmax(1)
        return q[torch.arange(n), yhat].numpy()

    row = {"dataset": prep.name, "groups": Mg, "seed": seed, "n": n}
    for k in (1, 2):
        if k > Mg:
            continue
        top = np.argsort(-attr, 1)[:, :k]
        drop = np.zeros((n, Mg), bool); np.put_along_axis(drop, top, True, 1)
        row[f"comp{k}"] = float((p0 - prob_after(drop)).mean())
        rr = []
        for _ in range(5):
            rnd = np.argsort(rng.random((n, Mg)), 1)[:, :k]
            dr = np.zeros((n, Mg), bool); np.put_along_axis(dr, rnd, True, 1)
            rr.append((p0 - prob_after(dr)).mean())
        row[f"rand{k}"] = float(np.mean(rr))
    row["group_names"] = "|".join(info["group_names"])
    append_csv(os.path.join(out, "faithfulness_runs.csv"), [row])


# ------------------------------------------------------------------ E2 cross-dataset transfer
E2_NUM = ["duration", "fwd_pkts", "bwd_pkts", "fwd_ip_bytes", "bwd_ip_bytes", "fwd_bpp", "bwd_bpp"]


def e2_pool(prep):
    df = prep.capped
    cols = ["_e2_" + c for c in E2_NUM + adapters.E2_CATS]
    pool = df[cols + [c for c in df.columns if c.startswith("_p_")] + ["_family"]].copy()
    pool.columns = [c[4:] if c.startswith("_e2_") else c for c in pool.columns]
    feat = E2_NUM + adapters.E2_CATS
    pool = pool.drop_duplicates(subset=feat + ["_family"])
    nf = pool.groupby(feat, dropna=False)["_family"].transform("nunique")
    return pool[nf == 1].reset_index(drop=True)


def run_e2(preps, cfg, args, out):
    names = ["TON_IoT", "IoT-23", "BoT-IoT"]
    pools = {n: e2_pool(preps[n]) for n in names if n in preps}
    if len(pools) < 3:
        print("[E2] needs TON_IoT, IoT-23 and BoT-IoT; skipped"); return
    pairs = [((t,), t) for t in names] + [((s,), t) for s in names for t in names if s != t] + \
            [(tuple(s for s in names if s != t), t) for t in names]
    models = ["XGBoost", "MLP", "CG-Former", "CG-Former + Lcons"]
    runs_csv = os.path.join(out, "e2_runs.csv")
    done = done_keys(runs_csv, ["source", "target", "model", "seed"])
    for seed in cfg["seeds"]:
        for srcs, tgt in pairs:
            src_name = " + ".join(srcs)
            rng = np.random.default_rng(seed)
            tpool = pools[tgt]
            test_idx = tpool.sample(min(cfg["e2_test_rows"], len(tpool) // (2 if tgt in srcs else 1)),
                                    random_state=seed).index
            test = tpool.loc[test_idx]
            per = (cfg["e2_train_rows"] + cfg["e2_train_rows"] // 4) // len(srcs)
            trv = []
            for s in srcs:
                sp = pools[s].drop(index=test_idx) if s == tgt else pools[s]
                trv.append(sp.sample(min(per, len(sp)), random_state=seed).assign(_src=s))
            trv = pd.concat(trv, ignore_index=True)
            fams = [f for f in FAMILIES if f in set(trv["_family"])]
            trv = trv[trv["_family"].isin(fams)].reset_index(drop=True)
            va = trv.groupby("_family", group_keys=False).sample(frac=0.2, random_state=seed).index
            tr = trv.index.difference(va)
            data = pd.concat([trv, test.assign(_src=tgt)], ignore_index=True)
            te = np.arange(len(trv), len(data))
            # test families unseen in training cannot be predicted; encode them with an extra index
            allf = fams + [f for f in FAMILIES if f in set(test["_family"]) and f not in fams]
            parts = {"train": np.asarray(tr), "val": np.asarray(va), "test": te}
            d, info, _ = make_split(data, E2_NUM, adapters.E2_CATS, adapters.E2_GROUPS, allf, parts, cfg)
            K = len(fams)
            accepted, _ = R.validate(d["pred_tr"], np.array(allf)[d["y_tr"]], fams, True,
                                     cfg["rule_support"], cfg["rule_conf"])
            mva = R.feasible_mask(d["pred_va"], True, accepted, K)
            mte = R.feasible_mask(d["pred_te"], True, accepted, K)
            for name in models:
                if (src_name, tgt, name, str(seed)) in done:
                    continue
                print(f"[E2] {src_name} -> {tgt} seed={seed} {name}", flush=True)
                lv, lt, log, _, _ = fit_predict(name, d, info, K, cfg, seed, accepted, True)
                yte = d["y_te"]
                base = C.probs(lt).argmax(1)
                Kall = len(allf)
                append_csv(os.path.join(out, "preds_E2.csv"),
                           [{"dataset": f"{src_name} -> {tgt}", "model": name, "seed": seed,
                             "y_true": allf[a], "y_pred": allf[b]} for a, b in zip(yte, base)])
                append_csv(runs_csv, [{"source": src_name, "target": tgt, "model": name, "seed": seed,
                                       "mcc": M.mcc(yte, base, Kall), "n_train": len(tr), "n_val": len(va),
                                       "n_test": len(te), "train_families": "|".join(fams),
                                       "test_families": "|".join(sorted(set(test["_family"]))),
                                       "rules_accepted": "|".join(accepted)}])


# ------------------------------------------------------------------ duplicate-leakage control
def run_leakage(preps, cfg, args, out):
    runs_csv = os.path.join(out, "leakage_runs.csv")
    done = done_keys(runs_csv, ["dataset", "seed"])
    for name in cfg["leak_datasets"]:
        if name not in preps:
            continue
        p = preps[name]; a = p.adapted
        df = a.X.copy()
        for c in a.pred.columns:
            df["_p_" + c] = a.pred[c].to_numpy()
        df["_native"], df["_family"] = a.native.to_numpy(), a.family.to_numpy()
        df = df[df["_family"].isin(p.families)].reset_index(drop=True)          # no de-duplication
        df = P.class_cap(df, cfg["class_cap"], cfg["cap_seed"])
        df = P.row_cap(df, cfg["leak_rows"], cfg["cap_seed"])
        h = pd.util.hash_pandas_object(df[p.feat], index=False).to_numpy()
        for seed in cfg["leak_seeds"]:
            if (name, str(seed)) in done:
                continue
            parts = dict(zip(("train", "val", "test"), P.split(df, seed, cfg["split"])))
            d, info, _ = make_split(df, p.num, p.cat, p.groups, p.families, parts, cfg)
            K = len(p.families)
            lv, lt, _, _, _ = fit_predict("XGBoost", d, info, K, cfg, seed, {}, p.flow)
            mcc = M.mcc(d["y_te"], lt.argmax(1), K)
            share = float(np.isin(h[parts["test"]], h[parts["train"]]).mean())
            print(f"[leak] {name} seed={seed} mcc={mcc:.3f} test-in-train={share:.3f}", flush=True)
            append_csv(runs_csv, [{"dataset": name, "seed": seed, "rows": len(df), "mcc_naive": mcc,
                                   "test_rows_in_train": share}])


# ------------------------------------------------------------------ E5 robustness
E5_MODELS = ["XGBoost", "XGBoost (log input)", "MLP (log input)", "CG-Former", "CG-Former + Lcons"]


def run_e5(preps, cfg, args, out):
    runs_csv = os.path.join(out, "e5_runs.csv")
    done = done_keys(runs_csv, ["dataset", "noise", "level", "model", "seed"])
    for name in cfg["e5_datasets"]:
        if name not in preps:
            continue
        p = preps[name]; K = len(p.families)
        for seed in cfg["seeds"]:
            parts = dict(zip(("train", "val", "test"), P.split(p.df, seed, cfg["split"])))
            d, info, pre = make_split(p.df, p.num, p.cat, p.groups, p.families, parts, cfg)
            ytr_names = p.df["_family"].iloc[parts["train"]].to_numpy()
            accepted, _ = R.validate(d["pred_tr"], ytr_names, p.families, p.flow,
                                     cfg["rule_support"], cfg["rule_conf"])     # frozen on clean labels
            test_df = p.df.iloc[parts["test"]]
            for name_m in E5_MODELS:
                todo = [("label", 0.0)] + [("label", e) for e in cfg["e5_label_noise"]] + \
                       [("feature", 0.0)] + [("feature", s) for s in cfg["e5_feature_noise"]]
                if all((name, n, str(l), name_m, str(seed)) in done for n, l in todo):
                    continue
                rows = []
                # clean model, also used for the feature-noise test sets
                print(f"[E5] {name} seed={seed} {name_m} clean + feature noise", flush=True)
                _, lt, _, _, model = fit_predict(name_m, d, info, K, cfg, seed, accepted, p.flow)
                m0 = M.mcc(d["y_te"], lt.argmax(1), K)
                rows += [dict(noise="label", level=0.0, mcc=m0), dict(noise="feature", level=0.0, mcc=m0)]
                for s in cfg["e5_feature_noise"]:
                    rng = np.random.default_rng(10_000 * seed + int(100 * s))
                    noisy = test_df.copy()
                    if p.num:
                        z = rng.standard_normal((len(noisy), len(p.num)))
                        noisy[p.num] = noisy[p.num].to_numpy(float) * np.exp(s * z)
                    xn, xc = pre.transform(noisy)
                    raw = P.raw_numeric(noisy, p.num)
                    rows.append(dict(noise="feature", level=s,
                                     mcc=M.mcc(d["y_te"], predict_any(name_m, model, xn, xc, raw), K)))
                for e in cfg["e5_label_noise"]:
                    print(f"[E5] {name} seed={seed} {name_m} label noise {e}", flush=True)
                    rng = np.random.default_rng(20_000 * seed + int(100 * e))
                    dn = dict(d); y = d["y_tr"].copy()
                    flip = rng.random(len(y)) < e
                    shift = rng.integers(1, K, flip.sum())
                    y[flip] = (y[flip] + shift) % K                              # a different family, uniform
                    dn["y_tr"] = y
                    _, lt, _, _, _ = fit_predict(name_m, dn, info, K, cfg, seed, accepted, p.flow)
                    rows.append(dict(noise="label", level=e, mcc=M.mcc(d["y_te"], lt.argmax(1), K)))
                append_csv(runs_csv, [dict(dataset=name, model=name_m, seed=seed, **r) for r in rows])


def predict_any(name, model, xn, xc, raw):
    if name in NEURAL:
        return M.predict_logits(model, xn, xc).argmax(1)
    X = P.tree_matrix(xn if name.endswith("(log input)") else raw, xc)
    return model.predict_proba(X).argmax(1)


# ------------------------------------------------------------------ settings log
def settings_log(cfg, out, audit, prov):
    import sklearn, scipy
    info = {"config": cfg, "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "cpu_count": os.cpu_count()}
    for lib in ("xgboost", "lightgbm"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            info[lib] = None
    try:
        with open("/proc/cpuinfo") as fh:
            info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except Exception:
        info["cpu_model"] = platform.processor()
    with open(os.path.join(out, "settings_log.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    with open(os.path.join(out, "audit.json"), "w") as fh:
        json.dump(audit, fh, indent=1, default=str)
    with open(os.path.join(out, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1, default=str)
