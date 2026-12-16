"""Run the v4 protocol end to end.

  python run_all.py --exp E1 E2 LEAK E5 --out results            # full rerun (downloads data)
  python run_all.py --exp E1 --datasets TON_IoT --seeds 0 1      # part of it
  python run_all.py --summarize-only --out results               # rebuild tables and figures

E3 (ablation), E4 (cost) and the faithfulness test come from the E1 runs.
Runs are resumable: finished (dataset, model, seed) rows are skipped.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nsiot import config, experiments as X, summarize  # noqa: E402


REQUIRED = {
    "TON_IoT": ["type", "proto", "conn_state", "dst_port", "duration", "src_bytes", "dst_bytes", "src_pkts",
                "dst_pkts", "src_ip_bytes", "dst_ip_bytes"],
    "Edge-IIoTset": ["Attack_type", "arp.opcode", "icmp.checksum", "tcp.flags", "tcp.dstport", "udp.port"],
    "BoT-IoT": ["category", "proto", "state", "dport", "dur", "spkts", "dpkts", "sbytes", "dbytes"],
    "IoT-23": ["proto", "conn_state", "id.resp_p", "duration", "orig_bytes", "resp_bytes", "orig_pkts",
               "resp_pkts", "orig_ip_bytes", "resp_ip_bytes", "label", "detailed-label"],
    "CICIoT2023": ["TCP", "UDP", "ICMP", "ARP", "Rate"],
}


def check_data(a):
    import pandas as pd
    from nsiot.adapters import _read_zeek
    from nsiot.data_sources import locate
    ok = True
    for d in a.datasets:
        try:
            paths = locate(d, a.data_root, a.cache, not a.no_download, {})
        except Exception as e:
            print(f"{d}: NOT FOUND ({e})"); ok = False; continue
        p = paths[0]
        cols = list(_read_zeek(p).columns) if d == "IoT-23" else list(pd.read_csv(p, nrows=5).columns)
        miss = [c for c in REQUIRED[d] if c not in cols]
        print(f"{d}: {len(paths)} file(s), e.g. {p}\n   columns: {cols}\n   missing: {miss or 'none'}")
        ok &= not miss
    print("DATA CHECK:", "OK" if ok else "PROBLEMS ABOVE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=["E1", "E2", "LEAK", "E5"], choices=["E1", "E2", "LEAK", "E5"])
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--models", nargs="+", help="E1 models (default: all seven)")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--data-root", help="folder holding the raw files (else /kaggle/input, else download)")
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override a setting, e.g. class_cap=8000 wall_clock_s=150")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true",
                    help="only build and cache the prepared data of --datasets (one process per dataset in the notebook)")
    ap.add_argument("--check-data", action="store_true",
                    help="only locate the raw files and check that the columns the adapters need exist")
    a = ap.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = type(config.DEFAULTS[k])(v) if isinstance(config.DEFAULTS[k], (int, float)) else eval(v)
    if a.seeds is not None:
        over["seeds"] = a.seeds
    cfg = config.get(over)
    os.makedirs(a.out, exist_ok=True)

    if a.check_data:
        check_data(a); return
    if not a.summarize_only:
        need = set(a.datasets)
        status_file = os.path.join(a.out, "prep_status.json")
        bad = set()
        if not a.prepare_only and os.path.exists(status_file):
            with open(status_file) as fh:
                bad = {d for d, rc in json.load(fh).items() if rc != 0}
            if bad:
                print(f"skipping datasets whose preparation failed: {sorted(bad)}", flush=True)
        if a.prepare_only:
            pass                                  # prepare exactly --datasets, nothing more
        elif "E2" in a.exp:
            need |= {"TON_IoT", "IoT-23", "BoT-IoT"}
        if "E5" in a.exp and not a.prepare_only:
            need |= set(cfg["e5_datasets"])
        if "LEAK" in a.exp and not a.prepare_only:
            need |= set(cfg["leak_datasets"]) & set(a.datasets)
        need -= bad
        prov, audit, preps = {}, [], {}
        failed = {}
        for d in [d for d in config.DATASETS if d in need]:
            print(f"== preparing {d}", flush=True)
            try:
                preps[d] = X.prepare(d, cfg, a, prov, audit)
            except Exception as e:  # one broken dataset must not stop the others
                import traceback
                traceback.print_exc()
                failed[d] = repr(e)
                print(f"!! {d} FAILED: {e!r}; continuing without it", flush=True)
            X.settings_log(cfg, a.out, audit, prov)
        if failed:
            with open(os.path.join(a.out, "prepare_failures.json"), "w") as fh:
                json.dump(failed, fh, indent=1)
        if a.prepare_only:
            print("prepared:", sorted(preps), "failed:", sorted(failed))
            sys.exit(1 if failed else 0)
        a.datasets = [d for d in a.datasets if d in preps]
        if "E1" in a.exp:
            for d in a.datasets:
                X.run_e1(preps[d], cfg, a, a.out)
        if "LEAK" in a.exp:
            X.run_leakage(preps, cfg, a, a.out)
        if "E2" in a.exp:
            X.run_e2(preps, cfg, a, a.out)
        if "E5" in a.exp:
            X.run_e5(preps, cfg, a, a.out)
        X.settings_log(cfg, a.out, audit, prov)

    summarize.run(a.out)
    scripts = os.path.join(HERE, "scripts")
    preds = os.path.join(a.out, "preds_E1.csv")
    if os.path.exists(preds):
        met = os.path.join(a.out, "metrics")
        r1 = subprocess.run([sys.executable, os.path.join(scripts, "ids_metrics.py"), preds, "--out", met],
                            check=False).returncode
        r2 = subprocess.run([sys.executable, os.path.join(scripts, "make_figures.py"), "--measured",
                             os.path.join(a.out, "measured"), "--metrics", met, "--preds", preds,
                             "--out", os.path.join(a.out, "figures")], check=False).returncode
        print(f"ids_metrics exit {r1}; make_figures exit {r2}", flush=True)
        if r1 or r2:
            sys.exit(3)


if __name__ == "__main__":
    main()
