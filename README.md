# Optivolt — EV Depot Intelligence Portal

Optivolt is a Python and Streamlit application for electric vehicle (EV) depot electricity-demand forecasting, grid-capacity assessment and fleet electrification planning. Developed as an applied machine-learning project for End-Point Assessment (EPA), it combines historical demand analysis, depot-specific LSTM models, model lifecycle management and interactive decision support. It is a research and demonstration system, not a certified operational grid-control platform.

## Live application

[Launch Optivolt EV Intelligence](https://optivolt-ev-intelligence-mndvjjsaebdeycxfxjfjgc.streamlit.app/)

## Objectives

- Analyse quarter-hourly depot electricity demand and data quality.
- Compare forecasting models using chronological held-out evidence and nine evaluation criteria.
- Forecast demand across short and long horizons and identify potential capacity constraints.
- Assess fleet expansion and managed charging scenarios without changing the underlying baseline forecast.
- Support registration of additional depots, dataset updates, model training, evaluation and controlled activation.

## Portal functionality

| Page | Purpose |
|---|---|
| Overview | Depot and application summary |
| Depot Setup | Register depots, configure capacity, upload and validate historical observations, train candidate models and manage versions |
| Demand Prediction | Select a depot and horizon, generate forecasts, inspect demand, energy, capacity headroom and historical reliability evidence |
| Fleet Growth & Capacity Planning | Reuse the demand forecast and test combined growth and charging assumptions |
| Model Performance | Inspect held-out metrics, comparisons, plots and model limitations |
| System Alerts | Review capacity warnings derived from the saved forecast |
| Reports | Review forecast and capacity assessment outputs |
| Archive History | Review saved dataset and model version records |
| Admin Settings / Users & Settings | Manage application settings and authorised workspace access |

The portal includes sign-in, account registration and workspace management. Persistent login and startup navigation are areas of ongoing improvement; cloud-local storage is not guaranteed to survive restarts.

## Forecasting methods

| Method | Supported horizon | Approach |
|---|---|---|
| LSTM 1 | 2, 4, 6, 12, 24, 48, 72 hours | Recursive quarter-hour predictions using the preceding 96 readings (24 hours) |
| Hybrid | 7 and 14 days | LSTM 1 for the first 72 hours followed by historical demand profiles |
| LSTM 2 | 30 days (720 hours) | Separate direct multi-output model: 60 complete days of input, 2,880 quarter-hour output values |

Method selection is rule-based, according to horizon, model availability and input suitability; it is not a competition that automatically selects the model with the lowest error. A hybrid fallback may be used where the dedicated long-term model cannot be used. The actual method should be identified in the forecast output. LSTM 2 requires 60 consecutive complete days ending at 23:45 and predicts from the latest observation. Future-date simulations may use historical profiles; these are not live measurements. Hybrid forecasting is not a third trained neural network.

## Data and depot configuration

The original demonstration uses historical UK Power Networks (UKPN) Optimise Prime demand datasets at 15-minute resolution. The following default planning thresholds are configurable assumptions, not verified physical connection ratings.

| Depot | Default capacity (kW) |
|---|---:|
| Bexleyheath | 17 |
| Camden | 21 |
| Dartford | 45 |
| Islington | 13 |
| Mount Pleasant | 260 |
| Orpington | 14 |
| Premier Park | 70 |
| Victoria | 29 |
| Whitechapel | 55 |

Additional depots can be registered with their own data and capacity settings. Dataset checks, chronological partitioning, candidate training and explicit model activation support a controlled model lifecycle. Model artefacts, scaling parameters and evaluation metadata must remain associated with the correct depot and version. Training is separate from ordinary forecast generation. Synthetic training augmentation in research experiments is distinct from synthetic future-date simulation in the portal.

## Capacity and fleet planning

The portal compares forecast demand with configured capacity and a warning threshold (normally 80% of capacity). Outputs include peak demand (kW), energy (kWh), spare capacity (kW and percentage), utilisation, historical observed peaks and percentile-based risk context where available, and cumulative warning/breach exposure. Warning exposure includes breach exposure; it is not necessarily continuous or a countdown.

Fleet planning can combine demand growth, fixed site load, coincidence uplift, managed charging reduction, flexible charging, charging time shifts, temporary surges and peak-period load caps. These are hypothetical assumptions rather than verified charging schedules. Energy suppressed by a load cap may need to be delivered later or elsewhere. Alerts and reports reuse the selected depot's saved forecast rather than independently fitting another model.

## Model evaluation

| Criterion | Preferred direction |
|---|---|
| Mean absolute error (MAE, kW) | Lower |
| Root mean squared error (RMSE, kW) | Lower |
| R² | Higher |
| Capacity-breach recall | Higher |
| False alarm ratio (FP / predicted alerts) | Lower |
| F1 score | Higher |
| Balanced accuracy | Higher |
| Peak-demand MAE (kW) | Lower |
| Training duration (seconds) | Lower, among trained models |

Confusion matrices, actual-versus-predicted plots, residuals and baseline comparisons provide additional context. Undefined or unrecorded metrics should remain unavailable, not be replaced by zero. A persistence baseline requires no model fitting. Peak-error definitions and evaluation horizons must be stated with each result.

The original Bexleyheath four-model comparison uses previous-day persistence, Random Forest, XGBoost and LSTM. The separate synthetic-augmented research run in `experiments/` is not the same evaluation as the portal's original saved-model comparison. For registered LSTM 1 candidates, held-out one-step (15-minute) metrics do not establish recursive multi-step accuracy. Direct LSTM 2 metrics describe 30-day forecast windows; overlapping windows count forecast instances, not unique events. Hybrid forecast accuracy is not established by either model's standalone scores.

See [Experiment evidence and provenance](experiments/README.md) for results, reproduction instructions and distinctions between research and deployed models.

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

See [experimental evidence](experiments/README.md) for reproducibility and limitations. Fresh research scores and weights are not automatically deployed.

## Technology

Python, Streamlit, pandas, NumPy, TensorFlow/Keras, scikit-learn, XGBoost, Plotly and GitHub. Offline research scripts additionally use Matplotlib and TensorFlow-backed Keras. The portal is designed for Streamlit Community Cloud deployment.

## Run locally (Windows PowerShell)

Clone or open the current repository using its actual GitHub URL. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use the Python version supported by the repository dependencies. Keep datasets, saved model artefacts and configuration in their expected locations. Configure any required secrets privately; never commit credentials. On Streamlit Community Cloud select the current repository, branch and `app.py` entry point. The current deployment link is provided in the Live application section above.

## Limitations and future work

- Historical data may not represent current operations; source readings and simulated profiles must be distinguished.
- Recursive errors can accumulate, historical profiles can miss unusual peaks, and low average error does not guarantee breach detection.
- Capacity limits are planning assumptions. Forecasts and alerts are not guarantees of operational safety.
- New depots require adequate history, compatible active models and saved metadata. Not every legacy model has all nine metrics recorded.
- Cloud-local accounts, uploads, forecasts and model versions may require backups or durable storage.
- Future work includes independent horizon-specific validation, improved peak detection and uncertainty estimates, live metering integration, weather and charging schedules, durable storage and improved authentication/navigation.

**Optivolt — Forecasting electricity demand. Supporting smarter EV depot planning.**
