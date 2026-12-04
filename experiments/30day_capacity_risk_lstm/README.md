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


## Experimental scripts

All six scripts are located in `experiments/short_term_and_30day_forecasting/`. Open the repository in VS Code, select the Python interpreter with TensorFlow and research dependencies installed, open the desired script and press **Ctrl+F5**. No launcher or terminal arguments are needed for normal execution.

| Script | Purpose | Retrains? |
|---|---|---|
| `optivolt_experiment.py` | Preprocessing, chronological splitting, augmentation, four-model comparison and direct 30-day training | Yes, research models |
| `verify_forecasting_results.py` | Recalculate nine criteria from saved predictions | No |
| `hybrid_forecasting_experiment.py` | Evaluate saved hybrid forecasts against persistence | No |
| `registered_depot_evaluation.py` | Audit saved candidate evaluation metadata | No |
| `model_selection_validation.py` | Test automatic selection rules | No |
| `capacity_planning_validation.py` | Test planning transformations and independently calculate energy and capacity summaries | No |

The main experiment reads `data/processed/depot_demand.csv` when available. Training and verification results are saved in `experiments/short_term_and_30day_forecasting/new_runs/`. Additional validation results are saved in repository-root `experiment_outputs/`. Keep datasets and models in their existing locations. The hybrid script also requires the original Premier Park CSV at repository root and matching model, scaler and metadata in `models/`.

### Latest results (4 December 2026)

- Bexleyheath fresh research run: LSTM wins seven of nine criteria; MAE 0.579 kW, recall 62.5% (110 of 176 breaches).
- Direct 30-day research: lower MAE than persistence at all nine depots, using 30 overlapping test windows per depot.
- Premier Park hybrid: two seven-day windows; MAE 8.093 kW versus baseline 6.654 kW. Both missed all three breaches. No 14-day result was saved.
- Model selection: 48/48 rule tests passed. Capacity planning: 9/9 transformation tests passed. Neither is an end-to-end UI test.
- Registered depot audit: no saved candidate evaluation found locally; validation remains outstanding.

See [experimental evidence](../README.md) for reproducibility and limitations. Fresh research scores and weights are not automatically deployed.

## Detailed fresh-run evidence

The main experiment uses chronological 70/15/15 partitions and training-only synthetic augmentation. The verification script selects the latest complete run, falling back to archived tables. Supporting modules `validation_common.py` and `validation_metrics.py` must remain beside the scripts. The registered audit requires an authorised organisation's `depot_versions` folder; it reads metadata only. Source-dependent validation scripts may require revision when application logic changes.

### Bexleyheath one-step comparison (5,616 observations; 17 kW threshold)

| Criterion | Persistence | RF | XGBoost | LSTM |
|---|---:|---:|---:|---:|
| MAE (kW) | 3.047 | 0.660 | 0.617 | 0.579 |
| RMSE (kW) | 5.305 | 1.406 | 1.368 | 1.348 |
| R² | -0.173 | 0.918 | 0.922 | 0.924 |
| Recall (%) | 22.2 | 60.2 | 58.5 | 62.5 |
| False alarm ratio (%) | 76.2 | 13.8 | 16.3 | 16.0 |
| F1 | 0.229 | 0.709 | 0.689 | 0.717 |
| Balanced accuracy (%) | 59.9 | 80.0 | 79.1 | 81.1 |
| Peak MAE (kW) | 11.435 | 2.527 | 2.587 | 2.263 |
| Training seconds | N/A | 5.110 | 0.922 | 186.719 |

RF wins false alarm ratio; XGBoost wins training speed. LSTM TP 110, FP 21, FN 66, TN 5419. These are not recursive 72-hour metrics.

### Direct 30-day research

| Depot | Persistence MAE (kW) | LSTM MAE (kW) |
|---|---:|---:|
| Bexleyheath | 3.666 | 2.749 |
| Camden | 3.048 | 2.573 |
| Dartford | 7.330 | 4.367 |
| Islington | 3.365 | 2.938 |
| Mount Pleasant | 36.383 | 22.972 |
| Orpington | 2.253 | 2.017 |
| Premier Park | 6.722 | 5.031 |
| Victoria | 6.605 | 4.772 |
| Whitechapel | 6.919 | 5.223 |

30 overlapping windows per depot are not independent months. The first six depots use synthetic augmentation, the last three real training only. No controlled augmentation ablation or full nine-criterion long-term evaluation is established.

### Additional validation

- Hybrid: `experiment_outputs/hybrid_20261204_100450_672243/`. 1,344 intervals, 70 kW threshold. Hybrid/baseline RMSE 13.273/12.122 kW; R² 0.134/0.278; peak MAE 53.444/41.268 kW. Both recall and F1 zero; balanced accuracy 50/48.96%. False alarm ratio undefined/100%; training duration N/A. Hybrid no alerts, baseline 28 false alerts. Provenance assumes saved cutoff matches weights.
- Model selection: `experiment_outputs/model_selection_20261204_095409_939253/`, including 12 artifact-unavailable cases. Does not test widgets, callbacks or inference.
- Capacity planning: `experiment_outputs/capacity_planning_20261204_095615_438513/`. At 20 kW capacity, growth increased peak from 18 to 22.5 kW. Combined growth and cap reduced peak to 12 kW but suppressed 133.55 kWh. Shift moved 8.87 kWh outside the evaluated window.
- Registered audit: no records found; no validation claim.

Preserve historical and fresh runs separately. Results describe tested artifacts, not necessarily current deployed weights.
