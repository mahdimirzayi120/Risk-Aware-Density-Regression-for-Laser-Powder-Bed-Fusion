# Risk-aware density regression for LPBF

University of Tehran, Machine Learning, Fall 2026 (graduate). Team: F. Asghari, M. M. Mirzaei, A. Nateghi, A. Ghassa. Mentor: Faezeh Mozaffari.

The project predicts the relative density of laser powder bed fusion parts and studies how to avoid accepting defective ones (RD < 95%). The method, C-TDWR, is a kernel ridge regression with a bounded one-sided weight, an asymmetric penalty and a threshold-crossing term.

## Setup

Python 3.11 or newer; no GPU. Tested on 2 CPU cores with 8 GB RAM.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce

| Step | Command | Output |
|---|---|---|
| All development experiments (about 35 min) | `./run_dev.sh` | `results/tables`, `results/predictions`, `configs/final_lock.json` |
| Held-out test with the locked configuration (about 2 min) | `PYTHONPATH=src:experiments python experiments/09_final_test.py --reproduce` | `results/predictions/test_*.parquet` |
| Tables | `PYTHONPATH=src python experiments/10_summarise.py` | `results/tables/*.csv` |
| Figures | `PYTHONPATH=src python experiments/11_figures_eda.py` and `12_figures_results.py` | `results/figures` |
| Paper tables | `PYTHONPATH=src python report/phase3/make_tables.py` | `report/phase3/tables` |

On Windows use Git Bash or WSL, or set `PYTHONPATH=src;experiments` and run the numbered scripts in order.

`experiments/Phase2_walkthrough_FA.ipynb` and `Phase3_walkthrough_FA.ipynb` explain the code step by step in Persian and run in a few minutes.

## Where each paper result comes from

| Paper item | Script | File |
|---|---|---|
| Table 1 (development) | 02, 03, 10 | `phase2_summary.csv`, `phase3_dev_summary.csv`; intervals in `phase3_dev_bootstrap.csv` |
| Table 2 (test) | 08, 09, 10 | `test_summary.csv`, `test_bootstrap.csv` |
| Table 3, Figure 6 (calibration) | 04, 09, 10 | `kshot_dev_summary.csv`, `kshot_test_summary.csv` |
| Figure 1 | 11 | `data/processed.csv` |
| Figure 2 | 02, 12 | `predictions/phase2_oof.parquet` |
| Figure 3 | 12 | computed in the script |
| Figure 4 | 03, 12 | `phase3_loss_surface.csv` |
| Figure 5 | 03, 10, 12 | `phase3_dev_bootstrap.csv` |
| Sensitivity | 07 | `sensitivity.csv` |

## Layout

`src/lpbf` library (`ctdwr.py` holds the method, `mixed.py` the calibration), `configs` settings and the frozen test configuration, `experiments` numbered scripts and notebooks, `results` raw predictions, tables and figures, `data` dataset and split, `report` reports with sources.

## Written by the team and borrowed parts

Own code: weights, objective and solver, selection rule, calibration, twin-paper linking, bootstrap. Standard models come from scikit-learn. DenseWeight follows Steininger et al. (2021). The data come from Barrionuevo et al. (2025); see `data/README.md`.

## Test set

It was opened once, on the date in `results/test_opening_log.txt`, after the configuration was frozen. `--reproduce` only recomputes that locked configuration.
