# NSIoT: leakage-controlled evaluation of an ontology-constrained concept-token Transformer for IoT/IIoT intrusion detection

Code and result files for the paper

> Phan Thanh Son, Truong Phi Ho, Ha Van Muon. *A Leakage-Controlled Evaluation of an Ontology-Constrained Concept-Token Transformer for IoT/IIoT Intrusion Detection on Five Benchmarks.* Submitted to the Journal of Science and Technology on Information Security (JSTIS).

The repository holds the `nsiot` package (data adapters, leakage-controlled splits, the concept-token model CG-Former, the baselines and the experiments E1–E6), the two Kaggle notebooks that produced every number in the paper, the scripts that redraw Figs. 3–8, the label mapping, the provenance record with the SHA-256 of every raw file, and the result tables.

**No dataset is redistributed here.** The raw files are downloaded from their public sources (see [Data](#data)).

## What produced which result

| Experiments | Notebook | Kaggle run | Result folder |
|---|---|---|---|
| E1 (main comparison), E2 (transfer), E3 (ablation), E4 (cost), E5 (label noise), leakage controls, faithfulness | `nsiot_v4_kaggle.ipynb` | December 15, 2026, CPU, about 4 h 25 min | `results/run4_2026-12-15/` |
| E6 (class-weighted XGBoost, FT-Transformer with d = 64) | `nsiot_v6_controls.ipynb` | December 16, 2026, CPU, 5,315 s | `results/run5_2026-12-16/` |

Both notebooks are self-contained: their `%%writefile` cells write the same `nsiot/` package that is in this repository (the v6 notebook adds the E6 models; it reuses the same splits). The notebooks are stored without outputs.

The CSV files in `results/` were transcribed from the Kaggle output viewer (run 4) and from the run log (run 5, files ending in `_from_log.csv`). `results/run4_2026-12-15/settings_log.md` lists the software versions and the settings logged by the run. The original Kaggle output of both runs (split manifests, `provenance.json`, `settings_log.json`, `audit.json`, per-run CSVs and tables) is in `results/run4_2026-12-15/kaggle_output/` and `results/run5_2026-12-16/kaggle_output/`; the transcribed CSVs carry the same values in a wider layout.

## Repository layout

```
nsiot/                  package: config, data sources, adapters, pipeline, models, experiments, summaries
run_all.py              command-line entry point (E1, E2, LEAK, E5; E3/E4/faithfulness come from E1)
nsiot_v4_kaggle.ipynb   Kaggle notebook for E1–E5 (run 4)
nsiot_v6_controls.ipynb Kaggle notebook for E6 (run 5)
scripts/
  make_figures_v5.py    Figs. 3–7 from results/run4_2026-12-15
  make_fig8_v6.py       Fig. 8 from results/run5_2026-12-16
  ids_metrics.py, make_figures.py, extra_report.py   helpers used inside the notebooks
tools/
  build_notebook.py, build_notebook_v6.py            rebuild the notebooks from nsiot/
  import_kaggle_outputs.py                           add the full Kaggle output (manifests etc.) to results/
tests/smoke_test.py     small synthetic end-to-end check (writes to tests/smoke_out, ignored by git)
data/
  label_mapping.json        native label -> attack family, generated from nsiot/adapters.py
  dataset_files_sha256.csv  every raw file used: source URL, revision, access time, size, SHA-256
figures/                Figs. 3–8 as in the paper
results/                result tables of the two runs (see above)
```

## Reproducing the experiments on Kaggle (CPU)

1. On Kaggle, create a new notebook with **File > Import Notebook** and upload `nsiot_v4_kaggle.ipynb` (E1–E5) or `nsiot_v6_controls.ipynb` (E6).
2. In the notebook settings set **Accelerator: None** (CPU) and **Internet: On**. The notebook downloads the data itself; no Kaggle dataset needs to be attached.
3. Run all cells. The full E1–E5 run took about 4 h 25 min on the free CPU instance (4 vCPU, the code uses 2 threads); E6 took about 1.5 h.
4. Download `nsiot_v4_results.zip` or `nsiot_v6_results.zip` from the notebook's **Output** tab. It contains the metrics, tables, predictions, `provenance.json`, `settings_log.json`, `audit.json` and the split manifests.

The run downloads each Hugging Face file at the pinned revision and stops if that revision is no longer available. It records the SHA-256 of every file it reads in `provenance.json`; compare it with `data/dataset_files_sha256.csv` to confirm that a rerun used the same bytes.

## Running locally

Python 3.13 was used for the paper. Install the pinned versions and run:

```bash
pip install -r requirements.txt
python run_all.py --check-data                         # find or download the raw files, check columns
python run_all.py --exp E1 E2 LEAK E5 --out results_local
python run_all.py --summarize-only --out results_local # rebuild tables
```

Use `--data-root` to point to raw files you already have, `--datasets` and `--seeds` to run a part. Runs are resumable.

## Redrawing the figures

```bash
python scripts/make_figures_v5.py results/run4_2026-12-15 figures   # Figs. 3-7
python scripts/make_fig8_v6.py results/run5_2026-12-16 figures      # Fig. 8
```

With the result files in this repository both scripts produce images identical to those in `figures/`.

## Data

All five datasets are public. The files used in the paper were downloaded on December 15, 2026 and are listed with their source URL, revision, size and SHA-256 in `data/dataset_files_sha256.csv` and `results/run4_2026-12-15/provenance.json` (Table XVIII of the paper).

| Dataset | Source used | Revision |
|---|---|---|
| TON_IoT (network) | Hugging Face mirror `codymlewis/TON_IoT_network` | `b953d93` |
| Edge-IIoTset | Hugging Face mirror `Sunayanajagadesh/ML_EdgeIIoT_dataset` | `c230ea8` |
| BoT-IoT (merged 5% extract) | Hugging Face mirror `GoelPriyanka22/BoT_IoT_5percent_merged` | `0d73701` |
| IoT-23 (11 scenarios, Zeek `conn.log.labeled`) | Stratosphere Lab, mcfp.felk.cvut.cz | n/a |
| CICIoT2023 (CSV) | Hugging Face mirror `bencorn/CIC-IoT-2023` | `dac6afc` |

Four sources are third-party mirrors; we did not compare them with the original distributions. Please cite the original dataset papers when you use the data, and respect each dataset's terms of use.

## Splits and manifests

Splits are 60/20/20, stratified by attack family, with `random_state` equal to the seed (seeds 0–4). For every dataset and seed the run writes `manifests/{dataset}_seed{seed}.json` (sizes and SHA-256 of the train, validation and test index arrays) and `.npz` (the indices). The manifests of both runs are included in `results/run4_2026-12-15/kaggle_output/manifests/` and `results/run5_2026-12-16/kaggle_output/manifests/` (5 datasets × 5 seeds each); run 5 reuses the run 4 splits, so the two sets are identical. They were added from the Kaggle result zips with:

```bash
python tools/import_kaggle_outputs.py --run4 nsiot_v4_results.zip --run5 nsiot_v6_results.zip
```

The tool copies the manifests, `provenance.json`, `settings_log.json`, `audit.json` and the measured tables into `results/<run>/kaggle_output/` and rewrites `SHA256SUMS.txt`.

## Label mapping

`data/label_mapping.json` maps the native labels of each dataset to six families (Benign, DoS, Recon, Exploit, Malware, Spoof). It is generated from `nsiot/adapters.py`, which is the authoritative version. Labels that match no rule are dropped.

## Integrity

`SHA256SUMS.txt` lists the SHA-256 of every file in the repository. Check with `sha256sum -c SHA256SUMS.txt`.

## Citation

See `CITATION.cff`. The DOI will be added after the archived release is created.

## License

MIT (see `LICENSE`). The license choice is provisional and may be changed by the authors before the first release.
