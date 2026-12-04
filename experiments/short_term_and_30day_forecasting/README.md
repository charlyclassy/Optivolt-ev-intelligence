# Short-term and direct 30-day demand forecasting — archived research

`optivolt_experiment.py` is a standalone research workflow, not the Streamlit entry point. It audits nine UKPN datasets, prepares chronological partitions (70/15/15), generates synthetic profiles from training data, compares four models at Bexleyheath, trains direct 30-day models and exports tables and figures. Numeric source readings flagged `observed=0` are retained by the script; do not describe every retained value as independently verified metering.

## Bexleyheath archived comparison

The saved `tables/short_term_model_comparison.csv` records 5,616 held-out forecast instances, 176 actual above-threshold intervals and an illustrative 17 kW threshold. These are one-step comparisons, not 24-hour recursive accuracy.

| Criterion | Persistence | RF | XGBoost | LSTM |
|---|---:|---:|---:|---:|
| MAE (kW) | 3.047 | 0.660 | 0.617 | 0.562 |
| RMSE (kW) | 5.305 | 1.406 | 1.368 | 1.352 |
| R² | -0.173 | 0.918 | 0.922 | 0.924 |
| Recall (%) | 22.2 | 60.2 | 58.5 | 65.9 |
| False alarm ratio (%) | 76.2 | 13.8 | 16.3 | 17.1 |
| F1 (%) | 22.9 | 70.9 | 68.9 | 73.4 |
| Balanced accuracy (%) | 59.9 | 80.0 | 79.1 | 82.7 |
| Peak-demand MAE (kW) | 11.435 | 2.527 | 2.587 | 2.166 |
| Training seconds | N/A (archived 0) | 5.734 | 0.906 | 661.110 |

LSTM leads seven criteria but misses 60 of 176 actual breaches. RF leads false alarm ratio and XGBoost leads trained-model speed. The original archived winner table counts persistence as the speed winner; the table above distinguishes no fitting from training speed. Peak MAE here is interval error conditional on actual demand above capacity. A separate recursive 24-hour illustration is exported and must not be confused with one-step metrics.

## Direct 30-day research

60 days of quarter-hour input predict 30 days directly. The archived results record 59 test windows per depot and lower MAE than persistence in all nine depots. The first six depots use 276 synthetic training windows in addition to 184 real training windows; Premier Park, Victoria and Whitechapel use no synthetic training windows. See `tables/30day_all_depots_test_metrics.csv` for exact values. LSTM MAE ranges from 2.091 kW (Orpington) to 21.786 kW (Mount Pleasant). These results do not prove capacity-breach detection or equivalence to deployed weights.

## Reproduce a new run

Install research dependencies in a separate environment:

```bash
python -m pip install numpy pandas matplotlib scikit-learn xgboost keras torch
python optivolt_experiment.py --archive /path/to/30days.zip --output rerun_outputs
```

The input ZIP must contain `30days/UKPN_OptimisePrime_*.csv` for all nine depots; it is not included in this experiment subfolder. The script defaults to Keras with the torch backend, seed 42, 25 short-term epochs and 20 long-term epochs. `--no-augment-long` disables long-term synthetic augmentation. Use a separate output directory to preserve original evidence. Training results may vary by environment. This documentation update did not execute training.

Saved evidence: `tables/`, `figures/`, and the archived engineering report. The report and original figures are retained unchanged; they describe the archived experiment, not necessarily the latest portal implementation.


## VS Code execution update
Open the Python script and choose Run Python File (or Ctrl+F5). No arguments required. `verify_forecasting_results.py` in the forecasting folder recalculates archived augmented results (5,616 rows), not the original portal comparison. `optivolt_experiment.py` performs fresh experimental training using the bundled sibling capacity-risk data folder; it is not a deployed-model audit. Direct 30-day target windows now cannot cross split boundaries; results may differ or training may stop if a split is insufficient. Persistence training duration is not applicable. The historical risk training script remains a separate classifier, not portal LSTM 2. Fresh training defaults to TensorFlow-backed Keras and saves in timestamped `new_runs` folders. Verification scripts do not retrain. No hybrid or registered-model backtest is claimed by these historical scripts.

## Additional current-application validation scripts
Open each file in VS Code and use Run Python File or Ctrl+F5. No terminal arguments or launcher required. Outputs are timestamped under repository `experiment_outputs/`.

- `hybrid_forecasting_experiment.py`: Premier Park, 7/14-day latest-observation backtest using the actual repository hybrid and recursive functions, saved scalers and recorded holdout cutoff. Requires TensorFlow and matching model metadata. Complete observed target windows only; no training. If no windows qualify, no metrics are claimed. Training duration is unavailable; peak MAE is on actual breach intervals.
- `registered_depot_evaluation.py`: choose your authorised organisation's `depot_versions` directory in the graphical picker. Audits saved candidate/baseline metadata, not a new inference experiment. Missing metrics remain blank; outputs may contain private depot names.
- `model_selection_validation.py`: evaluates actual source decision expressions for automatic selection against 48 expected cases, including missing artifacts. Does not test UI callbacks or inference.
- `capacity_planning_validation.py`: executes the current source transformation block against nine deterministic fixtures, including energy shifted beyond the horizon and capped energy. Summaries are independently calculated; not a UI test or historical accuracy study.

The two functional scripts intentionally fail if the expected source structure changes. Tested against the supplied 3 December 2026 source snapshots: 48/48 selection cases and 9/9 scenario cases passed. Hybrid inference and graphical file selection require local testing. No production model or application file is changed.
