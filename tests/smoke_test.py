"""SMOKE TEST ONLY - SYNTHETIC DATA - NOT RESULTS.

Writes small random files in the five raw layouts (same column names as the real files),
runs every experiment with tiny settings, and checks that each output file is produced.
The numbers it prints mean nothing and must never be copied into the paper.

  python tests/smoke_test.py
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(HERE, "smoke_raw")
OUT = os.path.join(HERE, "smoke_out")
rng = np.random.default_rng(0)


def fam_shift(labels, fam_of):
    keys = sorted(set(fam_of.values()))
    return np.array([keys.index(fam_of[l]) for l in labels], float)


def ton(n=3000):
    types = ["normal", "dos", "ddos", "scanning", "injection", "xss", "password", "ransomware", "backdoor", "mitm"]
    t = rng.choice(types, n)
    s = np.array([types.index(x) for x in t], float)
    proto = np.where(t == "scanning", "icmp", np.where(np.isin(t, ["dos", "ddos"]), "udp", "tcp"))
    st = np.where(t == "scanning", "S0", "SF")
    df = pd.DataFrame({
        "src_ip": "10.0.0.1", "src_port": rng.integers(1024, 65535, n), "dst_ip": "10.0.0.2",
        "dst_port": rng.choice([80, 53, 22, 1883, 50000], n), "proto": proto, "service": rng.choice(["http", "dns", "-"], n),
        "duration": rng.exponential(1 + s), "src_bytes": rng.poisson(50 * (s + 1)), "dst_bytes": rng.poisson(30 * (s + 1)),
        "conn_state": st, "missed_bytes": 0, "src_pkts": rng.poisson(5 + s), "src_ip_bytes": rng.poisson(200 + 10 * s),
        "dst_pkts": rng.poisson(3 + s), "dst_ip_bytes": rng.poisson(100 + 5 * s), "dns_query": "example.org",
        "dns_qclass": rng.integers(0, 2, n), "dns_qtype": rng.integers(0, 3, n), "dns_rcode": 0,
        "dns_AA": rng.choice(["T", "F", "-"], n), "dns_RD": "-", "dns_RA": "-", "dns_rejected": "-",
        "ssl_version": "-", "ssl_cipher": "-", "ssl_resumed": "-", "ssl_established": "-", "ssl_subject": "-",
        "ssl_issuer": "-", "http_trans_depth": "-", "http_method": rng.choice(["GET", "POST", "-"], n),
        "http_uri": "/x", "http_version": "-", "http_request_body_len": rng.poisson(5 * s),
        "http_response_body_len": 0, "http_status_code": 0, "http_user_agent": "ua", "http_orig_mime_types": "-",
        "http_resp_mime_types": "-", "weird_name": "-", "weird_addl": "-", "weird_notice": "F",
        "label": (t != "normal").astype(int), "type": t})
    os.makedirs(os.path.join(RAW, "TON_IoT"), exist_ok=True)
    df.to_csv(os.path.join(RAW, "TON_IoT", "train_test_network.csv"), index=False)


def edge(n=3000):
    types = ["Normal", "DDoS_UDP", "DDoS_ICMP", "Port_Scanning", "SQL_injection", "XSS", "Password",
             "Backdoor", "Ransomware", "MITM"]
    t = rng.choice(types, n); s = np.array([types.index(x) for x in t], float)
    icmp = t == "DDoS_ICMP"; arp = t == "MITM"; udp = t == "DDoS_UDP"; tcp = ~(icmp | arp | udp)
    df = pd.DataFrame({
        "frame.time": "x", "ip.src_host": "1.1.1.1", "ip.dst_host": "2.2.2.2", "arp.dst.proto_ipv4": "0",
        "arp.opcode": np.where(arp, 1, 0), "arp.hw.size": np.where(arp, 6, 0), "arp.src.proto_ipv4": "0",
        "icmp.checksum": np.where(icmp, rng.integers(1, 9999, n), 0), "icmp.seq_le": np.where(icmp, 5, 0),
        "icmp.transmit_timestamp": 0, "icmp.unused": 0, "http.file_data": "0",
        "http.content_length": rng.poisson(s), "http.request.uri.query": "0", "http.request.method": rng.choice(["0", "GET"], n),
        "http.referer": "0", "http.request.full_uri": "0", "http.request.version": "0", "http.response": 0,
        "http.tls_port": 0, "tcp.ack": rng.integers(0, 9, n), "tcp.ack_raw": rng.integers(0, 999, n),
        "tcp.checksum": rng.integers(0, 999, n), "tcp.connection.fin": rng.integers(0, 2, n),
        "tcp.connection.rst": 0, "tcp.connection.syn": rng.integers(0, 2, n), "tcp.connection.synack": 0,
        "tcp.dstport": np.where(tcp, rng.choice([80, 1883, 502], n), 0), "tcp.flags": np.where(tcp, rng.integers(1, 30, n), 0),
        "tcp.flags.ack": 0, "tcp.len": np.where(tcp, rng.poisson(10 * (s + 1)), 0), "tcp.options": "0",
        "tcp.payload": "0", "tcp.seq": rng.integers(0, 9, n), "tcp.srcport": np.where(tcp, rng.integers(1024, 65535, n), 0),
        "udp.port": np.where(udp, rng.integers(1, 65535, n), 0), "udp.stream": 0, "udp.time_delta": rng.random(n),
        "dns.qry.name": "0", "dns.qry.name.len": 0, "dns.qry.qu": 0, "dns.qry.type": 0, "dns.retransmission": 0,
        "dns.retransmit_request": 0, "dns.retransmit_request_in": 0, "mqtt.conack.flags": 0,
        "mqtt.conflag.cleansess": 0, "mqtt.conflags": 0, "mqtt.hdrflags": rng.integers(0, 3, n), "mqtt.len": 0,
        "mqtt.msg_decoded_as": 0, "mqtt.msg": 0, "mqtt.msgtype": 0, "mqtt.proto_len": 0, "mqtt.protoname": "0",
        "mqtt.topic": "0", "mqtt.topic_len": 0, "mqtt.ver": 0, "mbtcp.len": rng.integers(0, 3, n),
        "mbtcp.trans_id": 0, "mbtcp.unit_id": 0, "Attack_label": (t != "Normal").astype(int), "Attack_type": t})
    # same value written two ways, as in the real file ("0" and "0.0")
    half = rng.random(n) < 0.5
    for c in ("http.content_length", "mqtt.len", "dns.qry.type"):
        v = df[c].astype(str)
        df[c] = np.where(half, v + ".0", v)
    os.makedirs(os.path.join(RAW, "Edge-IIoTset"), exist_ok=True)
    df.to_csv(os.path.join(RAW, "Edge-IIoTset", "ML-EdgeIIoT-dataset.csv"), index=False)


def bot(n=4000):
    cats = rng.choice(["DDoS", "DoS", "Reconnaissance", "Normal", "Theft"], n, p=[.3, .3, .3, .07, .03])
    s = np.array([["DDoS", "DoS", "Reconnaissance", "Normal", "Theft"].index(c) for c in cats], float)
    proto = np.where(cats == "Reconnaissance", rng.choice(["icmp", "arp", "tcp"], n), np.where(cats == "DDoS", "udp", "tcp"))
    df = pd.DataFrame({
        "pkSeqID": np.arange(n), "stime": 0, "flgs": rng.choice(["e", "e s"], n), "flgs_number": 1, "proto": proto,
        "proto_number": 1, "saddr": "a", "sport": 1, "daddr": "b", "dport": rng.choice([80, 53, 22], n), "pkts": rng.poisson(4 + s),
        "bytes": rng.poisson(300 + 30 * s), "state": np.where(cats == "Reconnaissance", "REQ", "CON"), "state_number": 1,
        "ltime": 0, "seq": 0, "dur": rng.exponential(1 + s), "mean": rng.random(n), "stddev": rng.random(n), "sum": rng.random(n),
        "min": 0, "max": rng.random(n), "spkts": rng.poisson(3 + s), "dpkts": rng.poisson(2), "sbytes": rng.poisson(200 + 9 * s),
        "dbytes": rng.poisson(100), "rate": rng.random(n) * (s + 1), "srate": rng.random(n), "drate": 0,
        "TnBPSrcIP": rng.poisson(1000), "N_IN_Conn_P_SrcIP": rng.poisson(5),
        "attack": (cats != "Normal").astype(int), "category": cats, "subcategory": "x"})
    os.makedirs(os.path.join(RAW, "BoT-IoT"), exist_ok=True)
    df.to_csv(os.path.join(RAW, "BoT-IoT", "bot_final.csv"), index=False)


ZEEK_FIELDS = ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service", "duration",
               "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history",
               "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tunnel_parents   label   detailed-label"]


def iot23():
    from nsiot.config import SOURCES
    labs = [("Benign", "-"), ("Malicious", "PartOfAHorizontalPortScan"), ("Malicious", "C&C"),
            ("Malicious", "Okiru"), ("Malicious", "Attack"), ("Malicious", "DDoS")]
    os.makedirs(os.path.join(RAW, "IoT-23"), exist_ok=True)
    for sc in SOURCES["IoT-23"]["scenarios"]:
        n = 400
        pick = rng.choice(len(labs), n, p=[.35, .25, .15, .15, .08, .02])
        s = pick.astype(float)
        proto = np.where(pick == 1, "tcp", rng.choice(["tcp", "udp", "icmp"], n))
        odd = sc.endswith("34-1")   # tail separated by tabs in the header, spaces/tabs mixed in rows
        fields = ZEEK_FIELDS[:-1] + ["tunnel_parents", "label", "detailed-label"] if odd else ZEEK_FIELDS
        lines = ["#separator \\x09", "#fields\t" + "\t".join(fields)]
        for i in range(n):
            l, d = labs[pick[i]]
            row = [str(i), "C1", "1.1.1.1", "1234", "2.2.2.2", str(rng.choice([23, 80, 8081])), proto[i], "-",
                   f"{rng.exponential(1 + s[i]):.3f}", str(rng.poisson(20 * s[i])), str(rng.poisson(5 * s[i])),
                   "S0" if pick[i] == 1 else "SF", "-", "-", "0", "S", str(rng.poisson(2 + s[i])),
                   str(rng.poisson(80 + 9 * s[i])), str(rng.poisson(1)), str(rng.poisson(40)),
                   f"-\t{l}   {d}" if odd else f"-   {l}   {d}"]
            lines.append("\t".join(row))
        with open(os.path.join(RAW, "IoT-23", f"{sc}.conn.log.labeled"), "w") as fh:
            fh.write("\n".join(lines) + "\n#close\n")


CIC_COLS = ["flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
            "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
            "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count", "urg_count", "rst_count",
            "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IPv", "LLC",
            "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Magnitue", "Radius", "Covariance",
            "Variance", "Weight"]


def cic():
    classes = ["Benign_Final", "DDoS-ICMP_Flood", "DoS-UDP_Flood", "Recon-PortScan", "SqlInjection",
               "Mirai-udpplain", "MITM-ArpSpoofing", "DNS_Spoofing"]
    for k, c in enumerate(classes):
        d = os.path.join(RAW, "CICIoT2023", "CSV", "CSV", c); os.makedirs(d, exist_ok=True)
        n = 300
        x = pd.DataFrame(rng.random((n, len(CIC_COLS))) + k * 0.1, columns=CIC_COLS)
        x["TCP"] = float(c in ("Recon-PortScan", "SqlInjection", "Benign_Final"))
        x["UDP"] = float(c in ("DoS-UDP_Flood", "Mirai-udpplain", "DNS_Spoofing"))
        x["ICMP"] = float(c == "DDoS-ICMP_Flood"); x["ARP"] = float(c == "MITM-ArpSpoofing")
        x.loc[x.index[:5], "Rate"] = np.inf; x.loc[x.index[5:8], "Srate"] = -np.inf   # as in the real files
        x.to_csv(os.path.join(d, f"{c}1.pcap.csv"), index=False)


def main():
    sys.path.insert(0, ROOT)
    for p in (RAW, OUT):
        shutil.rmtree(p, ignore_errors=True)
    ton(); edge(); bot(); iot23(); cic()
    sets = ["class_cap=400", "min_family_rows=20", "e1_rows=1500", "max_epochs=2", "wall_clock_s=20",
            "e2_train_rows=600", "e2_test_rows=600", "leak_rows=1500", "faith_rows=200", "latency_rows=200",
            "bot_per_category=500", "cic_rows_per_class=200",
            "rf={'n_estimators':20,'n_jobs':2}",
            "xgb={'n_estimators':20,'max_depth':4,'learning_rate':0.3,'tree_method':'hist','n_jobs':2}",
            "lgbm={'n_estimators':20,'n_jobs':2,'verbose':-1}",
            "leak_seeds=[0]", "e5_label_noise=[0.2]", "e5_feature_noise=[0.5]"]
    cmd = [sys.executable, os.path.join(ROOT, "run_all.py"), "--data-root", RAW, "--no-download",
           "--out", OUT, "--seeds", "0", "1", "--set"] + sets
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    with open(os.path.join(OUT, "SYNTHETIC_SMOKE_TEST_NOT_RESULTS.txt"), "w") as fh:
        fh.write("Every file in this folder comes from random synthetic data. Do not use any number.\n")
    want = ["e1_runs.csv", "preds_E1.csv", "preds_E3_projected.csv", "rules.csv", "e2_runs.csv", "leakage_runs.csv",
            "e5_runs.csv", "faithfulness_runs.csv", "audit.json", "settings_log.json", "provenance.json",
            "measured/e1_mcc.csv", "measured/e2_transfer.csv", "measured/e5_noise.csv", "measured/faithfulness.csv",
            "tables/table_IV_audit.csv", "tables/table_IX_calibration.csv", "tables/table_XI_rules_seed0.csv",
            "tables/table_XII_ablation.csv", "tables/table_XIII_cost.csv", "tables/table_XIV_leakage.csv",
            "tables/stats_E1.json", "metrics/metrics_summary.csv", "metrics/per_class.csv",
            "figures/fig3_e1_mcc_ci.png"]
    missing = [w for w in want if not os.path.exists(os.path.join(OUT, w))]
    print("SMOKE TEST (synthetic data):", "PASS" if not missing else f"MISSING {missing}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
