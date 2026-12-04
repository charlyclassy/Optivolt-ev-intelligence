# Optivolt — Experiment evidence and provenance

The research archive supports model selection and forecasting feasibility. It is not a complete validation of the current Streamlit portal. Preserve original results and distinguish fresh reruns from archived evidence.

| Evidence | Scope | Relationship to portal |
|---|---|---|
| [Short-term and direct 30-day forecasting](short_term_and_30day_forecasting/README.md) | Bexleyheath four-model comparison; nine-depot direct demand forecasts | Separate research run, including synthetic augmentation |
| [30-day capacity-risk LSTM](30day_capacity_risk_lstm/README.md) | Shared daily-resolution binary risk classifier | Historical research only; not the portal's LSTM 2 numerical forecast |
| Original portal model evidence (repository-root evaluation files, where retained) | Original Bexleyheath comparison and saved depot models | Separate artefacts and evaluation protocols |
| Registered depot model metadata | Candidate and active model versions | Runtime evidence, not included in this experiment ZIP |

## Important distinctions

The archived augmented Bexleyheath run has 5,616 held-out predictions and LSTM MAE 0.562 kW; the previously supplied original portal comparison has 7,392 predictions and LSTM MAE 0.591 kW. These are different runs, not interchangeable results. The original portal comparison records 60% breach recall versus 65.9% in the augmented run. Do not copy augmented scores into original model cards.

The nine criteria are MAE, RMSE, R², breach recall, false alarm ratio, F1, balanced accuracy, peak-demand MAE and training duration. The archived augmented scorecard assigns the zero-training persistence baseline the speed win. For a trained-model comparison, mark baseline training duration not applicable; XGBoost is the fastest trained model in that run. LSTM still wins seven criteria and Random Forest wins false alarm ratio. Preserve the original scorecard as evidence of its original convention.

## Outstanding validation

The archive does not independently validate 72-hour recursive performance for every active model, 7/14-day hybrid forecasts, current registered depot versions, fleet scenarios, alert/report consistency, account persistence or navigation. The portal's saved-model evaluation and runtime metadata should be used separately. A new experiment would require the exact current model artefacts, data, splits and thresholds. No new training or evaluation is claimed by this documentation update.
