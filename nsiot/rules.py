"""Rule base R1-R5 (Eq. 2), validation on the training split, feasible sets (Eq. 7) and projection (Eq. 8)."""
import numpy as np

ALL = {"Benign", "DoS", "Recon", "Exploit", "Malware", "Spoof"}
RULES = {
    "R1": ("ICMP", lambda p: p["icmp"], {"Benign", "DoS", "Recon", "Spoof"}, False),
    "R2": ("ARP", lambda p: p["arp"], {"Benign", "Recon", "Spoof"}, False),
    "R3": ("non-TCP", lambda p: (~p["tcp"]) & (p["udp"] | p["icmp"] | p["arp"]), ALL - {"Exploit"}, False),
    "R4": ("zero payload", lambda p: p["zero_payload"], ALL - {"Exploit"}, True),
    "R5": ("unanswered/rejected", lambda p: p["unanswered"], ALL - {"Exploit"}, True),
}


def bodies(pred, flow):
    """pred: frame with boolean predicate columns. Returns {rule: bool array}. R4/R5 need flow records."""
    out = {}
    for r, (_, f, _, flow_only) in RULES.items():
        b = np.asarray(f(pred), bool)
        out[r] = b if (flow or not flow_only) else np.zeros(len(pred), bool)
    return out


def validate(pred_tr, y_tr_names, families, flow, support=30, conf=0.995):
    """Return (accepted rules {r: allowed index set}, report rows)."""
    B = bodies(pred_tr, flow)
    present = set(families)
    accepted, report = {}, []
    for r, (name, _, allowed, _) in RULES.items():
        b = B[r]
        s = int(b.sum())
        c = float(np.isin(np.asarray(y_tr_names)[b], list(allowed)).mean()) if s else float("nan")
        excludes = bool(present - allowed)
        ok = s >= support and c >= conf and excludes
        report.append({"rule": r, "body": name, "support": s, "confidence": c,
                       "excludes_present_family": excludes, "accepted": ok})
        if ok:
            accepted[r] = np.array([i for i, f in enumerate(families) if f in allowed])
    return accepted, report


def feasible_mask(pred, flow, accepted, K):
    """Boolean (n, K) mask of Gamma_Omega(x)."""
    B = bodies(pred, flow)
    n = len(pred)
    m = np.ones((n, K), bool)
    for r, allowed in accepted.items():
        a = np.zeros(K, bool); a[allowed] = True
        m[B[r]] &= a
    return m


def body_matrix(pred, flow, accepted, K):
    """For the consistency penalty: (n, R) active flags and (R, K) excluded-label indicator."""
    B = bodies(pred, flow)
    rs = list(accepted)
    act = np.stack([B[r] for r in rs], 1).astype(np.float32) if rs else np.zeros((len(pred), 0), np.float32)
    exc = np.ones((len(rs), K), np.float32)
    for i, r in enumerate(rs):
        exc[i, accepted[r]] = 0.0
    return act, exc


def project(prob, mask):
    """Restrict to Gamma and renormalize. Rows with an empty Gamma get NaN (abstain)."""
    q = prob * mask
    s = q.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(s > 0, q / s, np.nan)
    return q


def violations(yhat, mask):
    return float((~mask[np.arange(len(yhat)), yhat]).mean())
