# Optivolt — Experimental evidence and reproducibility

## Current scripts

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

See [detailed forecasting documentation](short_term_and_30day_forecasting/README.md) for reproducibility and limitations. Fresh research scores and weights are not automatically deployed.

## Evidence provenance

- Original portal comparison: 7,392 Bexleyheath observations; LSTM MAE 0.591 kW.
- Archived augmented research: 5,616 observations; LSTM MAE 0.562 kW. Preserve archived tables and figures.
- Fresh research: `short_term_and_30day_forecasting/new_runs/20261204_093302/`; 5,616 observations, LSTM MAE 0.579 kW.
- Independent verification: `short_term_and_30day_forecasting/new_runs/verification_20261204_095202_076488/`.
- Additional validation: repository-root `experiment_outputs/`.
- [Historical capacity-risk classifier](30day_capacity_risk_lstm/README.md): separate daily-resolution classifier, not the portal numerical LSTM 2.

Do not combine results from different runs or horizons. Keep private organisation metadata and credentials out of GitHub. Missing metrics remain unavailable. Full active-model horizon validation, registered depot audit and end-to-end interface validation remain outstanding.
