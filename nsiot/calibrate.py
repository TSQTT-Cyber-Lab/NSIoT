"""Temperature scaling, ECE, abstention threshold tau, selective error, coverage and AURC (Section IV-D, V-C)."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def fit_temperature(logits, y):
    def nll(logT):
        return -log_softmax(logits / np.exp(logT), 1)[np.arange(len(y)), y].mean()
    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))


def probs(logits, T=1.0):
    return softmax(logits / T, 1)


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def choose_tau(conf, correct, target=0.01):
    """Lowest confidence threshold whose selective error on validation is <= target."""
    ok = np.isfinite(conf)
    c, r = conf[ok], correct[ok]
    order = np.argsort(-c)
    c, r = c[order], r[order]
    err = np.cumsum(~r) / np.arange(1, len(r) + 1)
    good = np.where(err <= target)[0]
    if len(good) == 0:
        return 1.0 + 1e-9                  # abstain on everything
    return float(c[good.max()])


def selective(conf, correct, tau):
    acc = np.isfinite(conf) & (conf >= tau)
    cov = float(acc.mean())
    se = float((~correct[acc]).mean()) if acc.any() else float("nan")
    return cov, se


def aurc(conf, correct):
    c = np.where(np.isfinite(conf), conf, -1.0)
    order = np.argsort(-c)
    r = ~correct[order]
    risk = np.cumsum(r) / np.arange(1, len(r) + 1)
    return float(risk.mean())
