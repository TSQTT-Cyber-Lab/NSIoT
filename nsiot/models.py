"""CG-Former (Eq. 3), FT-Transformer and MLP baselines, class-weighted loss (Eq. 4),
consistency penalty (Eqs. 5-6), and the tree baselines."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mcc(y, p, K):
    cm = np.zeros((K, K)); np.add.at(cm, (y, p), 1)
    t, q, c, s = cm.sum(1), cm.sum(0), np.trace(cm), cm.sum()
    den = np.sqrt(max(s ** 2 - (q ** 2).sum(), 0) * max(s ** 2 - (t ** 2).sum(), 0))
    return 0.0 if den == 0 else float((c * s - (t * q).sum()) / den)


class CatEmbed(nn.Module):
    def __init__(self, cards, d):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, d) for c in cards])

    def forward(self, xc, idx):
        out = 0
        for j in idx:
            out = out + self.emb[j](xc[:, j])
        return out


class CGFormer(nn.Module):
    """One token per concept group: t_m = W_m x_num(G_m) + b_m + sum_j E_j(c_j) + e_m, plus [CLS]."""

    def __init__(self, groups_num, groups_cat, cards, K, d=64, heads=4, layers=2, ff=128, dropout=0.1):
        super().__init__()
        self.gn, self.gc = groups_num, groups_cat         # lists (per group) of column indices
        M = len(groups_num)
        self.lin = nn.ModuleList([nn.Linear(max(len(g), 1), d) for g in groups_num])
        self.cat = CatEmbed(cards, d)
        self.gemb = nn.Parameter(torch.randn(M, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, K)

    def tokens(self, xn, xc):
        toks = []
        for m, (gn, gc) in enumerate(zip(self.gn, self.gc)):
            v = xn[:, gn] if gn else torch.zeros(len(xn), 1, device=xn.device)
            t = self.lin[m](v) if gn else self.lin[m].bias.expand(len(xn), -1)
            if gc:
                t = t + self.cat(xc, gc)
            toks.append(t + self.gemb[m])
        return torch.stack(toks, 1)

    def forward_tokens(self, T):
        h = torch.cat([self.cls.expand(len(T), -1, -1), T], 1)
        return self.head(self.norm(self.enc(h)[:, 0]))

    def forward(self, xn, xc):
        return self.forward_tokens(self.tokens(xn, xc))


class FTTransformer(nn.Module):
    """Feature tokenizer: one token per feature (Gorishniy et al.)."""

    def __init__(self, n_num, cards, K, d=32, heads=4, layers=2, ff=64, dropout=0.1):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_num, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(n_num, d))
        self.emb = nn.ModuleList([nn.Embedding(c, d) for c in cards])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, K)

    def forward(self, xn, xc):
        toks = [xn.unsqueeze(-1) * self.w + self.b] if xn.shape[1] else []
        toks += [e(xc[:, j]).unsqueeze(1) for j, e in enumerate(self.emb)]
        h = torch.cat([self.cls.expand(len(xn), -1, -1)] + toks, 1)
        return self.head(self.norm(self.enc(h)[:, 0]))


class MLP(nn.Module):
    def __init__(self, n_num, cards, K, hidden=(256, 128), dropout=0.1, emb=8):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, min(emb, c)) for c in cards])
        d_in = n_num + sum(min(emb, c) for c in cards)
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]; d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, K))

    def forward(self, xn, xc):
        z = [xn] + [e(xc[:, j]) for j, e in enumerate(self.emb)]
        return self.net(torch.cat(z, 1))


def class_weights(y, K):
    """Eq. (4): alpha_k proportional to (N/N_k)^(1/2), normalized to mean 1 over present classes."""
    n = np.bincount(y, minlength=K).astype(float)
    a = np.where(n > 0, np.sqrt(n.sum() / np.maximum(n, 1)), 0.0)
    a = a / a[n > 0].mean()
    return torch.tensor(a, dtype=torch.float32)


def build(name, info, K, cfg):
    if name == "CG-Former":
        return CGFormer(info["groups_num"], info["groups_cat"], info["cards"], K, **cfg["cg"])
    if name == "FT-Transformer":
        return FTTransformer(info["n_num"], info["cards"], K, **cfg["ftt"])
    if name == "MLP":
        return MLP(info["n_num"], info["cards"], K, **cfg["mlp"])
    raise ValueError(name)


def train_neural(name, info, data, K, cfg, seed, lam=0.0, rule_act=None, rule_exc=None):
    """data: dict with xn_tr, xc_tr, y_tr, xn_va, xc_va, y_va. Returns (model, log)."""
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(cfg["threads"])
    model = build(name, info, K, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    w = class_weights(data["y_tr"], K)
    Xn, Xc, Y = (torch.tensor(data[k]) for k in ("xn_tr", "xc_tr", "y_tr"))
    A = torch.tensor(rule_act) if (lam > 0 and rule_act is not None and rule_act.shape[1]) else None
    E = torch.tensor(rule_exc) if A is not None else None
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, ep, t0 = -2.0, None, 0, 0, time.time()
    stop = "max_epochs"
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Y), generator=g)
        for i in range(0, len(Y), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            logits = model(Xn[b], Xc[b])
            loss = F.cross_entropy(logits, Y[b], weight=w)
            if A is not None:
                p = logits.softmax(1)
                phi = A[b] * (p @ E.T)                                   # (n, R): B_r * sum_{k not in Y_r} p_k
                loss = loss + lam * phi.mean(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if time.time() - t0 > cfg["wall_clock_s"]:
                break
        yv = predict_logits(model, data["xn_va"], data["xc_va"]).argmax(1)
        score = mcc(data["y_va"], yv, K)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if time.time() - t0 > cfg["wall_clock_s"]:
            stop = "wall_clock"; break
        if bad >= cfg["patience"]:
            stop = "early_stop"; break
    model.load_state_dict(best_state)
    return model, {"epochs": ep, "stop": stop, "val_mcc": best, "train_s": time.time() - t0,
                   "params": sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def predict_logits(model, xn, xc, bs=8192):
    model.eval()
    out = [model(torch.tensor(xn[i:i + bs]), torch.tensor(xc[i:i + bs])) for i in range(0, len(xn), bs)]
    return torch.cat(out).numpy()


# ------------------------------------------------------------------ tree baselines
def train_tree(name, Xtr, ytr, Xva, yva, K, cfg, seed, sample_weight=None):
    t0 = time.time()
    if name == "Random Forest":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(random_state=seed, **cfg["rf"])
    elif name == "XGBoost":
        from xgboost import XGBClassifier
        m = XGBClassifier(random_state=seed, objective="multi:softprob", eval_metric="mlogloss", **cfg["xgb"])
    elif name == "LightGBM":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(random_state=seed, **cfg["lgbm"])
    else:
        raise ValueError(name)
    # trees see contiguous labels 0..K-1; all K classes are present in train by stratification
    m.fit(Xtr, ytr, sample_weight=sample_weight)
    return m, {"train_s": time.time() - t0, "params": tree_size(name, m)}


def tree_size(name, m):
    try:
        if name == "Random Forest":
            return int(sum(e.tree_.node_count for e in m.estimators_))
        if name == "XGBoost":
            return int(m.get_booster().trees_to_dataframe().shape[0])
        if name == "LightGBM":
            return int(m.booster_.trees_to_dataframe().shape[0])
    except Exception:
        return -1


def tree_proba(m, X, K):
    p = m.predict_proba(X)
    if p.shape[1] < K:                     # a class absent in training (should not happen)
        full = np.zeros((len(X), K)); full[:, m.classes_] = p; p = full
    return p
