> **Current portal relationship:** This archived probability classifier is not LSTM 2 in the operational portal. Preserve its original results; do not use them as numerical demand forecast accuracy.

# Nine-depot 30-day capacity-exceedance risk LSTM — ORIGINAL EXPERIMENT EVIDENCE

This is the original experiment created during prior analysis. The original training script was located in `90day_daily_resolution_LSTM_improvement.zip`. 
## What corresponds to the engineering report

- Report Section 7.5: historical shared LSTM, 90 daily input periods, four 30-day future blocks (days 1–7, 8–14, 15–21, 22–30), nine depots.
- Primary held-out review: 36 blocks, including 30 actual exceedance blocks and six non-exceedance blocks.
- LSTM: TP 27, FN 3, FP 1, TN 5; recall 90.0%, precision 96.4%, balanced accuracy 86.7%.
- Saved risk probabilities: probability MAE 0.17323997; Brier score 0.09297754.
- Previous-week rule: TP 30, FN 0, FP 2, TN 4; **higher recall** than the LSTM.
- LSTM output is a probability for whether any historical quarter-hour demand exceeds the illustrative 17 kW within a future block, NOT a 15-minute load prediction.
- The observed historical holdouts were explored in multiple experiments; they are not a new independent external validation. Only six of the 36 blocks were negatives. Four block outcomes from one depot/month are related, not independent replicates.

## Quick check without ML dependencies

`python verify_saved_results.py`

Reads `heldout_comparison.csv`, computes confusion counts, probability MAE and Brier score, and verifies exact agreement with `results.json`. Verified by execution while preparing this package. This **recalculates saved-result metrics**; it does not retrain.

## Full model training (optional)

`python 30day_capacity_risk_lstm/train_90day_daily_resolution_lstm.py` (from this outer experiment folder; the script is in the nested folder)

The nine original depot CSV files are under `data/`, and the adapted script produces output in `rerun_outputs/`. Requires Python, numpy, pandas, Keras 3 and PyTorch backend. It trains a new model. Even with the original seed, hardware/library differences can give different probabilities; do not present a fresh rerun as the original experiment without comparing results. The model was trained with Keras backend **torch** (not TensorFlow). Source script uses seed 2032, 90 days of daily features plus 10 recent-demand statistics, validation-selected threshold 0.825, weighted binary loss and early stopping.

## Evidence files

- `train_90day_daily_resolution_lstm.py`: portable version of original training script
- `heldout_comparison.csv`: original per-depot, per-block probabilities, labels and warnings
- `results.json`: original summary counts and comparisons
- `verified_metrics.json`: independently recalculated from CSV, checked against original results
- `shared_daily_resolution_lstm.keras`: archived fitted research model
- `scalers.npz` and `depot_stats.json`: original training normalization and depot-specific parameters
- `training_history.csv`: training and validation losses
- `daily_resolution_lstm_comparison.png`: original comparison graphic
- `data/`: original nine depot CSVs for running locally

##  Appendix F wording

**30-day capacity-exceedance risk experiment (Section 7.5):** The shared LSTM was trained using `train_90day_daily_resolution_lstm.py`, with daily-resolution features from the preceding 90 days and four probability outputs for days 1–7, 8–14, 15–21 and 22–30. Its historical held-out predictions and results are recorded in `heldout_comparison.csv` and `results.json`. The reproducibility check `verify_saved_results.py` recalculates the reported 27 correct warnings, three missed exceedances, one false warning and five correct no-warnings, as well as probability MAE and Brier score. This experimental model is separate from the direct 30-day kW forecasting model and from the portal's recursive forecasting feature.


## VS Code execution update
Open the Python script and choose Run Python File (or Ctrl+F5). No arguments required. `verify_forecasting_results.py` in the forecasting folder recalculates archived augmented results (5,616 rows), not the original portal comparison. `optivolt_experiment.py` performs fresh experimental training using the bundled sibling capacity-risk data folder; it is not a deployed-model audit. Direct 30-day target windows now cannot cross split boundaries; results may differ or training may stop if a split is insufficient. Persistence training duration is not applicable. The historical risk training script remains a separate classifier, not portal LSTM 2. Fresh training defaults to TensorFlow-backed Keras and saves in timestamped `new_runs` folders. Verification scripts do not retrain. No hybrid or registered-model backtest is claimed by these historical scripts.
