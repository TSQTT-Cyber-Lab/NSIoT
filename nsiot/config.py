"""All settings of the v4 protocol in one place.

Values marked CONFIRM are not stated in v4 (Table V shows [TBF]) or were
inferred while rebuilding the code. They are logged to settings_log.json
by every run, so the rerun itself fills the [TBF] cells of Table V.
"""
import copy

FAMILIES = ["Benign", "DoS", "Recon", "Exploit", "Malware", "Spoof"]
DATASETS = ["TON_IoT", "Edge-IIoTset", "BoT-IoT", "IoT-23", "CICIoT2023"]

GROUPS = ["Temporal", "FwdVolume", "BwdVolume", "Protocol", "Service", "ConnState",
          "PacketStats", "AppDNS", "AppHTTP", "AppTLS", "OT_MQTT", "OT_Modbus", "HostContext"]

# --- Data sources (Table XVIII of v4). Short SHAs are resolved to full SHAs at run time
# and the run stops if the resolved commit does not start with the short SHA.
SOURCES = {
    "TON_IoT": {"hf_repo": "codymlewis/TON_IoT_network", "revision": "b953d9388d2d",
                "files": ["train_test_network.csv"],
                "kaggle_glob": ["**/train_test_network.csv", "**/*TON*network*.csv"]},
    "Edge-IIoTset": {"hf_repo": "Sunayanajagadesh/ML_EdgeIIoT_dataset", "revision": "c230ea8572ce",
                     "files": ["ML-EdgeIIoT-dataset.csv"],
                     "kaggle_glob": ["**/ML-EdgeIIoT-dataset.csv"]},
    "BoT-IoT": {"hf_repo": "GoelPriyanka22/BoT_IoT_5percent_merged", "revision": "0d73701b8966",
                "files": ["bot_final.csv"],
                "kaggle_glob": ["**/bot_final.csv"]},
    "CICIoT2023": {"hf_repo": "bencorn/CIC-IoT-2023", "revision": "dac6afc7c1f6",
                   "prefix": "CSV/CSV/",            # CSV/CSV/<Class>/<Class>N.pcap.csv
                   "kaggle_glob": ["**/*.pcap.csv", "**/part-*.csv"]},
    # CONFIRM: v4 does not name the 10 scenarios. These 10 sum to exactly 1,211,383 flows,
    # the "Raw" value of Table IV, so they are very likely the set used.
    "IoT-23": {"base_url": "https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/",
               "scenarios": ["CTU-IoT-Malware-Capture-1-1", "CTU-IoT-Malware-Capture-3-1",
                             "CTU-IoT-Malware-Capture-8-1", "CTU-IoT-Malware-Capture-20-1",
                             "CTU-IoT-Malware-Capture-21-1", "CTU-IoT-Malware-Capture-34-1",
                             "CTU-IoT-Malware-Capture-42-1", "CTU-IoT-Malware-Capture-44-1",
                             "CTU-Honeypot-Capture-4-1", "CTU-Honeypot-Capture-5-1"],
               "kaggle_glob": ["**/conn.log.labeled", "**/*.conn.log.labeled"]},
}

DEFAULTS = {
    # adapter / audit
    "min_family_rows": 50,
    "class_cap": 5000,               # CONFIRM: per native class, Table V [TBF]
    "cap_seed": 0,
    "bot_per_category": 30000,       # CONFIRM: how v4 read 90,447 BoT-IoT rows is unknown;
                                     # all Normal and Theft rows are kept by this reservoir.
    "cic_rows_per_class": 10000,     # CONFIRM: v4 read 312,091 CICIoT2023 rows (sampled)
    "max_cat_levels": 50,
    # splits and rows
    "split": [0.6, 0.2, 0.2],
    "e1_rows": 40000,
    "e2_train_rows": 20000, "e2_test_rows": 20000,
    "leak_rows": 60000, "leak_seeds": [0, 1, 2],
    "leak_datasets": ["TON_IoT", "Edge-IIoTset", "IoT-23"],
    "seeds": [0, 1, 2, 3, 4],
    # neural training (Table V)
    "lr": 2e-3, "weight_decay": 1e-4, "batch": 1024, "max_epochs": 25, "patience": 4,
    "wall_clock_s": 150, "threads": 2, "lambda_cons": 0.5,
    "ftt64_wall_clock_s": 2400,       # v6: safety ceiling only; the run reports whether any run reached it
    "cg": {"d": 64, "heads": 4, "layers": 2, "ff": 128, "dropout": 0.1},
    "ftt": {"d": 32, "heads": 4, "layers": 2, "ff": 64, "dropout": 0.1},   # CONFIRM: only d=32 is in v4
    "mlp": {"hidden": [256, 128], "dropout": 0.1},                         # CONFIRM
    # trees: CONFIRM (v4: "library defaults except [TBF]")
    "rf": {"n_estimators": 300, "max_depth": None, "n_jobs": 2},
    "xgb": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "tree_method": "hist", "n_jobs": 2},
    "lgbm": {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.1, "n_jobs": 2, "verbose": -1},
    # rules
    "rule_support": 30, "rule_conf": 0.995,
    # calibration / abstention
    "ece_bins": 15, "sel_err": 0.01,
    # E4
    "latency_rows": 2000, "latency_passes": 3,
    # E5
    "e5_datasets": ["IoT-23", "CICIoT2023"],
    "e5_label_noise": [0.1, 0.2, 0.3], "e5_feature_noise": [0.25, 0.5, 1.0],
    # faithfulness
    "faith_rows": 2000, "faith_seed": 0,
}

E1_MODELS = ["MLP", "Random Forest", "XGBoost", "LightGBM", "FT-Transformer", "CG-Former", "CG-Former + Lcons"]


def get(overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return cfg
