"""Dataset adapters, step (i), (ii) and (v) of Section III-A, plus the E2 concept view.

Each adapter returns an `Adapted` object:
  X       feature frame (identifier, timestamp and free-text columns dropped)
  native  native label (spelling and case normalized)
  family  attack family (Section III-B), NaN when the native label is unmapped
  pred    protocol predicates: tcp, udp, icmp, arp, zero_payload, unanswered, packet_level
  groups  {column: concept group}
  cats    categorical columns
  flow    True for flow-level records (rules R4, R5 apply)
  e2      for TON_IoT, IoT-23, BoT-IoT: the 7 numeric + 3 categorical concept features of E2

The family mappings below are a reconstruction from the dataset authors' attack
descriptions. v4 says the mapping "is published with the code"; check it against the
mapping used for the v4 numbers before reporting (README, item CONFIRM-1).
"""
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- mappings
FAMILY_MAP = {
    "TON_IoT": {"normal": "Benign", "dos": "DoS", "ddos": "DoS", "scanning": "Recon",
                "injection": "Exploit", "xss": "Exploit", "password": "Exploit",
                "ransomware": "Malware", "backdoor": "Malware", "mitm": "Spoof"},
    "Edge-IIoTset": {"normal": "Benign", "ddos_udp": "DoS", "ddos_icmp": "DoS", "ddos_tcp": "DoS",
                     "ddos_http": "DoS", "port_scanning": "Recon", "fingerprinting": "Recon",
                     "vulnerability_scanner": "Recon", "sql_injection": "Exploit", "xss": "Exploit",
                     "password": "Exploit", "uploading": "Exploit", "backdoor": "Malware",
                     "ransomware": "Malware", "mitm": "Spoof"},
    "BoT-IoT": {"normal": "Benign", "dos": "DoS", "ddos": "DoS", "reconnaissance": "Recon",
                "theft": "Malware"},
}


def family_iot23(native):
    s = native.lower()
    if s in ("benign", "-") or s.startswith("benign"):
        return "Benign"
    if "portscan" in s:
        return "Recon"
    if "ddos" in s:
        return "DoS"
    if any(k in s for k in ("c&c", "okiru", "torii", "filedownload", "mirai", "heartbeat")):
        return "Malware"
    if s == "attack" or s.endswith("-attack"):
        return "Exploit"
    return np.nan


def family_cic(native):
    s = native.lower()
    if s.startswith("benign"):
        return "Benign"
    if s.startswith(("ddos", "dos")):
        return "DoS"
    if s.startswith("recon") or s.startswith("vulnerabilityscan"):
        return "Recon"
    if s.startswith(("sqlinjection", "xss", "commandinjection", "dictionarybruteforce",
                     "browserhijacking", "uploading")):
        return "Exploit"
    if s.startswith(("backdoor", "mirai")):     # CONFIRM: Mirai floods mapped to Malware
        return "Malware"
    if "spoof" in s:
        return "Spoof"
    return np.nan


# --------------------------------------------------------------------------- concepts
WEB, DNS = {80, 443, 8080, 8000, 8008, 8443, 8888}, {53, 5353}
REMOTE = {21, 22, 23, 2323, 3389, 5900}
OT_IOT = {502, 102, 1883, 8883, 5683, 5684, 20000, 44818, 47808, 2404}
INFRA = {67, 68, 123, 137, 138, 139, 161, 162, 445, 514, 1900}


def service_class(port):
    p = pd.to_numeric(port, errors="coerce").fillna(-1).astype(int)
    out = np.full(len(p), "other", dtype=object)
    out[p.isin(WEB)] = "web"
    out[p.isin(DNS)] = "dns"
    out[p.isin(REMOTE)] = "remote"
    out[p.isin(OT_IOT)] = "ot_iot"
    out[p.isin(INFRA)] = "infra"
    out[(p >= 49152) & (p <= 65535)] = "ephemeral"
    return out


ZEEK_STATE = {"SF": "complete", "S1": "established", "S2": "established", "S3": "established",
              "S0": "no_reply", "SH": "no_reply", "SHR": "no_reply", "RSTOS0": "no_reply",
              "REJ": "rejected_reset", "RSTO": "rejected_reset", "RSTR": "rejected_reset"}
ARGUS_STATE = {"FIN": "complete", "CLO": "complete", "CON": "established", "ACC": "established",
               "REQ": "no_reply", "INT": "no_reply", "RST": "rejected_reset", "URP": "rejected_reset"}


def state_concept(s, table):
    return s.astype(str).str.strip().str.upper().map(table).fillna("other").to_numpy()


# --------------------------------------------------------------------------- helpers
@dataclass
class Adapted:
    name: str
    X: pd.DataFrame
    native: pd.Series
    family: pd.Series
    pred: pd.DataFrame
    groups: dict
    cats: list
    flow: bool
    raw_rows: int
    e2: pd.DataFrame = None
    notes: list = field(default_factory=list)


def _num(s):
    s = pd.Series(s)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    s = s.astype(str).str.strip().replace({"-": None, "": None, "nan": None, "None": None})
    return pd.to_numeric(s, errors="coerce")


FLOAT_LIMIT = 1e30          # inside float32 range, so the tree models never see an overflow
INF_LOG = {}                # column -> number of non-finite values replaced (logged by the runner)


def _finite(v, col=None):
    """Replace +inf/-inf by the largest/smallest finite value of the column, NaN by 0, and clip
    to +-FLOAT_LIMIT. CICIoT2023 rate columns hold inf (division by a zero duration)."""
    v = pd.Series(v, dtype=float)
    a = v.to_numpy(copy=True)
    bad = np.isinf(a)
    if bad.any():
        fin = a[np.isfinite(a)]
        hi = fin.max() if fin.size else 0.0
        lo = fin.min() if fin.size else 0.0
        a[np.isposinf(a)] = hi
        a[np.isneginf(a)] = lo
        if col is not None:
            INF_LOG[col] = INF_LOG.get(col, 0) + int(bad.sum())
    a = np.nan_to_num(a, nan=0.0)
    a = np.clip(a, -FLOAT_LIMIT, FLOAT_LIMIT)
    return pd.Series(a, index=v.index)


def coerce(X, force_cat=()):
    """Numeric where every non-missing value parses ('-' counts as missing -> 0), else categorical string."""
    cats = []
    for c in list(X.columns):
        if c in force_cat:
            X[c] = X[c].astype(str).str.strip(); cats.append(c); continue
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = _finite(X[c], c).to_numpy(); continue
        v = _num(X[c])
        present = X[c].astype(str).str.strip().replace({"-": None, "": None, "nan": None}).notna().sum()
        if v.notna().sum() < present:
            X[c] = X[c].astype(str).str.strip(); cats.append(c)
        else:
            X[c] = _finite(v, c).to_numpy()
    return X, cats


def _assign(cols, rules, default=None):
    g = {}
    for c in cols:
        for pat, grp in rules:
            if re.search(pat, c, flags=re.I):
                g[c] = grp; break
        else:
            if default:
                g[c] = default
    return g


def _drop(df, cols):
    return df.drop(columns=[c for c in cols if c in df.columns])


def _preds(n, **kw):
    p = pd.DataFrame({k: np.zeros(n, bool) for k in
                      ("tcp", "udp", "icmp", "arp", "zero_payload", "unanswered", "packet_level")})
    for k, v in kw.items():
        p[k] = np.asarray(v, bool)
    return p


def _e2(duration, fp, bp, fb, bb, proto, svc, state):
    fp, bp, fb, bb = (np.asarray(_num(pd.Series(v)).fillna(0), float) for v in (fp, bp, fb, bb))
    return pd.DataFrame({
        "duration": np.asarray(_num(pd.Series(duration)).fillna(0), float),
        "fwd_pkts": fp, "bwd_pkts": bp, "fwd_ip_bytes": fb, "bwd_ip_bytes": bb,
        "fwd_bpp": np.where(fp > 0, fb / np.maximum(fp, 1), 0.0),
        "bwd_bpp": np.where(bp > 0, bb / np.maximum(bp, 1), 0.0),
        "proto": pd.Series(proto).astype(str).str.lower().str.strip().to_numpy(),
        "dst_svc": svc, "conn_state": state})


E2_GROUPS = {"duration": "Temporal", "fwd_pkts": "FwdVolume", "fwd_ip_bytes": "FwdVolume",
             "fwd_bpp": "FwdVolume", "bwd_pkts": "BwdVolume", "bwd_ip_bytes": "BwdVolume",
             "bwd_bpp": "BwdVolume", "proto": "Protocol", "dst_svc": "Service", "conn_state": "ConnState"}
E2_CATS = ["proto", "dst_svc", "conn_state"]

UNANS = {"no_reply", "rejected_reset"}


# --------------------------------------------------------------------------- adapters
def ton_iot(paths, cfg):
    df = pd.read_csv(paths[0], low_memory=False)
    raw = len(df)
    native = df["type"].astype(str).str.strip().str.lower()
    proto = df["proto"].astype(str).str.lower().str.strip()
    state = state_concept(df["conn_state"], ZEEK_STATE)
    svc = service_class(df["dst_port"])
    sb, db = _num(df["src_bytes"]).fillna(0), _num(df["dst_bytes"]).fillna(0)
    pred = _preds(raw, tcp=proto == "tcp", udp=proto == "udp", icmp=proto == "icmp",
                  arp=proto == "arp", zero_payload=(sb == 0) & (db == 0),
                  unanswered=pd.Series(state).isin(UNANS))
    e2 = _e2(df["duration"], df["src_pkts"], df["dst_pkts"], df["src_ip_bytes"], df["dst_ip_bytes"],
             proto, svc, state)
    X = _drop(df, ["src_ip", "src_port", "dst_ip", "dst_port", "ts", "uid", "dns_query",
                   "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent", "http_referrer",
                   "weird_addl", "label", "type"])
    X["dst_svc"] = svc
    X, cats = coerce(X, force_cat=("proto", "service", "conn_state", "dst_svc"))
    groups = _assign(X.columns, [(r"^duration$", "Temporal"), (r"^src_", "FwdVolume"),
                                 (r"^dst_(bytes|pkts|ip_bytes)$", "BwdVolume"), (r"^proto$", "Protocol"),
                                 (r"^(service|dst_svc)$", "Service"),
                                 (r"^(conn_state|missed_bytes|weird_)", "ConnState"),
                                 (r"^dns_", "AppDNS"), (r"^http_", "AppHTTP"), (r"^ssl_", "AppTLS")],
                     default="HostContext")
    fam = native.map(FAMILY_MAP["TON_IoT"])
    return Adapted("TON_IoT", X, native, fam, pred, groups, cats, True, raw, e2)


EDGE_DROP = ["frame.time", "ip.src_host", "ip.dst_host", "arp.dst.proto_ipv4", "arp.src.proto_ipv4",
             "http.file_data", "http.request.uri.query", "http.referer", "http.request.full_uri",
             "tcp.payload", "tcp.options", "dns.qry.name", "mqtt.msg", "tcp.srcport", "tcp.ack_raw",
             "tcp.seq", "tcp.ack", "tcp.checksum", "icmp.checksum", "icmp.seq_le",
             "icmp.transmit_timestamp", "udp.stream", "udp.port", "mbtcp.trans_id",
             "tcp.dstport", "Attack_label", "Attack_type"]


def edge_iiot(paths, cfg):
    # pandas' C parser crashed (segmentation fault) on this file on Kaggle (pandas 2.3.3, Python 3.13).
    # The pure-Python parser is slower but cannot crash the process; every column is read as text
    # and coerce() decides numeric vs categorical exactly as for the other datasets.
    df = pd.read_csv(paths[0], engine="python", dtype=str, keep_default_na=True)
    raw = len(df)
    native = df["Attack_type"].astype(str).str.strip().str.lower()
    n = lambda c: _num(df[c]).fillna(0) if c in df.columns else pd.Series(np.zeros(raw))
    arp = n("arp.opcode") > 0
    icmp = (n("icmp.checksum") != 0) | (n("icmp.seq_le") != 0) | (n("icmp.unused") != 0)
    tcp = (n("tcp.flags") != 0) | (n("tcp.dstport") > 0) | (n("tcp.srcport") > 0)
    udp = (n("udp.port") > 0) & ~tcp
    pred = _preds(raw, tcp=tcp, udp=udp, icmp=icmp & ~tcp & ~udp, arp=arp, packet_level=np.ones(raw))
    svc = service_class(df["tcp.dstport"]) if "tcp.dstport" in df.columns else np.full(raw, "other")
    X = _drop(df, EDGE_DROP)
    X["dst_svc"] = svc
    # Audit (v4 Table IV gave 9,073 unique rows; the value-level count here is much lower).
    # The file stores the same number in several spellings ("0", "0.0", "0.000000"); a pandas
    # C-parser read with mixed dtypes keeps those spellings apart, so text-level de-duplication
    # counts them as different rows. Both counts are logged; de-duplication uses values.
    text_unique = int(pd.util.hash_pandas_object(X.astype(str), index=False).nunique())
    X, cats = coerce(X, force_cat=("dst_svc",))
    value_unique = int(pd.util.hash_pandas_object(X, index=False).nunique())
    spelled = {c: int(df[c].dropna().astype(str).str.strip().nunique()) for c in X.columns
               if c in df.columns and c not in cats}
    valued = {c: int(X[c].nunique()) for c in spelled}
    multi = {c: (spelled[c], valued[c]) for c in spelled if spelled[c] > valued[c]}
    print(f"Edge-IIoTset audit: {raw} rows, {text_unique} unique as text, {value_unique} unique as values; "
          f"columns with several spellings of one value: {len(multi)}", flush=True)
    groups = _assign(X.columns, [(r"^(arp|icmp)\.", "Protocol"), (r"^tcp\.(flags|connection)", "ConnState"),
                                 (r"^tcp\.len$", "PacketStats"), (r"^udp\.time_delta", "Temporal"),
                                 (r"^http\.", "AppHTTP"), (r"^dns\.", "AppDNS"), (r"^mqtt\.", "OT_MQTT"),
                                 (r"^mbtcp\.", "OT_Modbus"), (r"^dst_svc$", "Service")],
                     default="PacketStats")
    fam = native.map(FAMILY_MAP["Edge-IIoTset"])
    a = Adapted("Edge-IIoTset", X, native, fam, pred, groups, cats, False, raw)
    a.notes.append({"edge_unique_rows_text": text_unique, "edge_unique_rows_value": value_unique,
                    "edge_columns_multi_spelling(text_levels,value_levels)": multi})
    return a


BOT_DROP = ["pkSeqID", "stime", "ltime", "saddr", "daddr", "sport", "dport", "seq", "attack",
            "category", "subcategory", "flgs_number", "proto_number", "state_number"]


def _bot_read(path, per_cat, seed):
    """Reservoir sample of at most `per_cat` rows per native category over the whole file."""
    rng = np.random.default_rng(seed)
    keep, seen = {}, {}
    for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False):
        cat = chunk["category"].astype(str).str.strip().str.lower()
        for c, part in chunk.groupby(cat.values):
            pool = keep.get(c)
            pool = part if pool is None else pd.concat([pool, part])
            seen[c] = seen.get(c, 0) + len(part)
            if len(pool) > per_cat:
                pool = pool.sample(per_cat, random_state=int(rng.integers(1 << 31)))
            keep[c] = pool
    # note: chunk-wise re-sampling is a valid reservoir only approximately; counts are logged
    return pd.concat(keep.values(), ignore_index=True), seen


def bot_iot(paths, cfg):
    df, seen = _bot_read(paths[0], cfg["bot_per_category"], cfg["cap_seed"])
    raw = len(df)
    native = df["category"].astype(str).str.strip().str.lower()
    proto = df["proto"].astype(str).str.lower().str.strip()
    state = state_concept(df["state"], ARGUS_STATE)
    svc = service_class(df["dport"])
    pred = _preds(raw, tcp=proto == "tcp", udp=proto == "udp", icmp=proto.isin(["icmp", "ipv6-icmp"]),
                  arp=proto == "arp", zero_payload=np.zeros(raw),   # Argus bytes include headers
                  unanswered=pd.Series(state).isin(UNANS))
    e2 = _e2(df["dur"], df["spkts"], df["dpkts"], df["sbytes"], df["dbytes"], proto, svc, state)
    X = _drop(df, BOT_DROP)
    X["dst_svc"] = svc
    X, cats = coerce(X, force_cat=("proto", "flgs", "state", "dst_svc"))
    groups = _assign(X.columns, [(r"^(dur|mean|stddev|sum|min|max)$", "Temporal"),
                                 (r"^(spkts|sbytes|srate)$", "FwdVolume"),
                                 (r"^(dpkts|dbytes|drate)$", "BwdVolume"),
                                 (r"^(proto|flgs)$", "Protocol"), (r"^dst_svc$", "Service"),
                                 (r"^state$", "ConnState"), (r"^(pkts|bytes|rate)$", "PacketStats")],
                     default="HostContext")
    fam = native.map(FAMILY_MAP["BoT-IoT"])
    a = Adapted("BoT-IoT", X, native, fam, pred, groups, cats, True, raw, e2)
    a.notes.append({"bot_rows_seen_per_category": seen})
    return a


ZEEK_TAIL = ["tunnel_parents", "label", "detailed-label"]


def _read_zeek(path):
    """Read an IoT-23 conn.log.labeled file whatever its tail layout.

    The last fields (tunnel_parents, label, detailed-label) are separated by tabs in some files
    and by runs of spaces in others, in the #fields header and in the rows independently, and
    the header of some files spells or splits them differently. The base Zeek columns are taken
    from the header; the tail of every row is split on any whitespace and named by position.
    """
    fields = None
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("#fields"):
                fields = line.rstrip("\r\n").split("\t")[1:]
                break
    if fields is None:
        raise ValueError(f"no #fields header in {path}")
    names = [w for f in fields for w in f.split()]
    tail_like = {"tunnel_parents", "label", "detailed-label", "detailed_label", "detailedlabel"}
    base = [n for n in names if n.lower() not in tail_like]
    df = pd.read_csv(path, sep="\t", comment="#", header=None, low_memory=False, dtype=str)
    nb = len(base)
    if df.shape[1] < nb:
        raise ValueError(f"{os.path.basename(path)}: {df.shape[1]} columns, fewer than the "
                         f"{nb} base Zeek fields of the header")
    head = df.iloc[:, :nb]
    tail = df.iloc[:, nb:].fillna("").astype(str).agg(" ".join, axis=1).str.strip()
    parts = tail.str.split(r"\s+", n=2, expand=True).reindex(columns=range(3))
    head.columns = base
    out = pd.concat([head.reset_index(drop=True), parts.reset_index(drop=True)], axis=1)
    out.columns = base + ZEEK_TAIL
    if out["label"].isna().all():
        raise ValueError(f"{os.path.basename(path)}: no label field found in the rows")
    out["detailed-label"] = out["detailed-label"].fillna("-").replace({"": "-"})
    return out


IOT23_SKIPPED = {}


def iot23(paths, cfg):
    parts = []
    for p in paths:
        try:
            parts.append(_read_zeek(p).assign(_scenario=os.path.basename(p)))
        except Exception as e:                # one bad file must not drop the whole dataset
            IOT23_SKIPPED[os.path.basename(p)] = str(e)
            print(f"IoT-23: skipped {os.path.basename(p)}: {e}", flush=True)
    if not parts:
        raise ValueError(f"IoT-23: no readable file ({IOT23_SKIPPED})")
    df = pd.concat(parts, ignore_index=True)
    raw = len(df)
    lab = df["label"].astype(str).str.strip()
    det = df["detailed-label"].astype(str).str.strip()
    native = np.where(lab.str.lower() == "benign", "benign", det.str.lower())
    native = pd.Series(native)
    proto = df["proto"].astype(str).str.lower().str.strip()
    state = state_concept(df["conn_state"], ZEEK_STATE)
    svc = service_class(df["id.resp_p"])
    ob, rb = _num(df["orig_bytes"]).fillna(0), _num(df["resp_bytes"]).fillna(0)
    pred = _preds(raw, tcp=proto == "tcp", udp=proto == "udp", icmp=proto == "icmp", arp=proto == "arp",
                  zero_payload=(ob == 0) & (rb == 0), unanswered=pd.Series(state).isin(UNANS))
    e2 = _e2(df["duration"], df["orig_pkts"], df["resp_pkts"], df["orig_ip_bytes"], df["resp_ip_bytes"],
             proto, svc, state)
    X = _drop(df, ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "tunnel_parents",
                   "label", "detailed-label", "local_orig", "local_resp", "_scenario"])
    left = [c for c in X.columns if "label" in str(c).lower()]
    if left:                                  # never let a label-like column reach the features
        print(f"IoT-23: dropping label-like columns {left}", flush=True)
        X = X.drop(columns=left)
    X["dst_svc"] = svc
    X, cats = coerce(X, force_cat=("proto", "service", "conn_state", "history", "dst_svc"))
    groups = _assign(X.columns, [(r"^duration$", "Temporal"), (r"^orig_", "FwdVolume"),
                                 (r"^resp_", "BwdVolume"), (r"^proto$", "Protocol"),
                                 (r"^(service|dst_svc)$", "Service"),
                                 (r"^(conn_state|history|missed_bytes)$", "ConnState")],
                     default="HostContext")
    fam = native.map(family_iot23)
    a = Adapted("IoT-23", X, native, fam, pred, groups, cats, True, raw, e2)
    a.notes.append({"iot23_files_read": int(len(parts)), "iot23_files_skipped": dict(IOT23_SKIPPED),
                    "iot23_label_counts": lab.str.lower().value_counts().to_dict()})
    return a


CIC_GROUPS = [(r"^(flow_duration|Duration|IAT)$", "Temporal"),
              (r"^(Rate|Srate|Drate)$", "FwdVolume"),      # CONFIRM: window packet rates
              (r"^(Protocol Type|TCP|UDP|ARP|ICMP|IPv|LLC|DHCP)$", "Protocol"),
              (r"(_flag_number|_count)$", "ConnState"),
              (r"^(HTTP|HTTPS|DNS|Telnet|SMTP|SSH|IRC)$", "Service")]


def ciciot(paths, cfg):
    per_class, frames = cfg["cic_rows_per_class"], []
    have = {}
    for p in sorted(paths):
        head = pd.read_csv(p, nrows=0)
        cls_from_dir = os.path.basename(os.path.dirname(p))
        if "label" in head.columns:                      # merged Kaggle layout
            d = pd.read_csv(p, low_memory=False)
            d["_native"] = d.pop("label").astype(str)
        else:                                            # HF per-class layout
            cls = "Benign" if cls_from_dir.lower().startswith("benign") else cls_from_dir
            if have.get(cls, 0) >= per_class:
                continue
            d = pd.read_csv(p, low_memory=False, nrows=per_class - have.get(cls, 0))
            d["_native"] = cls
        for c, k in d["_native"].value_counts().items():
            have[c] = have.get(c, 0) + k
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # cap per class for the merged layout too (fixed seed)
    sh = df.sample(frac=1.0, random_state=cfg["cap_seed"])
    df = sh[sh.groupby("_native").cumcount().to_numpy() < per_class].sort_index().reset_index(drop=True)
    raw = len(df)
    native = df.pop("_native").astype(str).str.strip()
    g = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(0) if c in df.columns else pd.Series(np.zeros(raw))
    tcp, udp, icmp, arp = g("TCP") > 0, g("UDP") > 0, g("ICMP") > 0, g("ARP") > 0
    pred = _preds(raw, tcp=tcp, udp=udp & ~tcp, icmp=icmp & ~tcp & ~udp, arp=arp & ~tcp & ~udp & ~icmp)
    X, cats = coerce(df.copy())
    cic_inf = {c: k for c, k in INF_LOG.items() if c in X.columns}
    print(f"CICIoT2023: replaced non-finite values in {len(cic_inf)} columns: {cic_inf}", flush=True)
    groups = _assign(X.columns, CIC_GROUPS, default="PacketStats")
    fam = native.map(family_cic)
    a = Adapted("CICIoT2023", X, native, fam, pred, groups, cats, False, raw)
    a.notes.append({"cic_nonfinite_replaced": cic_inf})
    return a


ADAPTERS = {"TON_IoT": ton_iot, "Edge-IIoTset": edge_iiot, "BoT-IoT": bot_iot,
            "IoT-23": iot23, "CICIoT2023": ciciot}
