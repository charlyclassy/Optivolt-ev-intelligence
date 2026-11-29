Enhanced Shared LSTM — Daily-Resolution Historical Demand Inputs
==============================================================
Forecast task: 90 days of historical daily summaries -> four risk outputs for future days 1-7, 8-14, 15-21, 22-30.
Model: genuine Keras LSTM with recent-demand input branch and sigmoid risk outputs.
Dataset: UKPN Optimize Prime historical depot data; nine depots.
17 kW is ILLUSTRATIVE, NOT a verified site electrical import limit.
Primary test: one fully held-out 30-day target period per depot; 36 weekly risk blocks total.
Training, validation and held-out target periods are chronologically separated per depot.
Normalisation statistics and the decision cutoff are selected using training / validation data only.
The test periods have already been investigated in earlier experiments, so these exploratory results do not constitute a fully independent study.
Predicted risk is not a forecast of exact demand in kW or exact timing of an exceedance.

Primary results:
   Previous LSTM: 23 TP, 1 FP, 7 FN, 5 TN (recall 76.7%).
   Daily-resolution LSTM: 27 TP, 1 FP, 3 FN, 5 TN (recall 90.0%).
   Previous-week baseline: 30 TP, 2 FP, 0 FN, 4 TN (recall 100%).

The three misses are the Islington blocks for days 8-14, 15-21 and 22-30.
The single false warning is Victoria days 1-7.

Files:
  train_90day_daily_resolution_lstm.py -- standalone experiment script; requires the nine depot datasets and load_days helper in the original working directory layout.
  shared_daily_resolution_lstm.keras -- trained experimental Keras model (backend torch).
  scalers.npz -- fitted input normalisation.
  depot_stats.json -- each depot's training-only demand scaling.
  results.json -- original raw evaluation.
  heldout_comparison.csv -- per-depot per-block predictions and outcomes.
  training_history.csv -- loss and validation loss.
  daily_resolution_lstm_comparison.png -- numerical comparison.

NOTE: The script uses absolute /mnt/data paths as supplied in the research workspace; update ROOT/OUT and helper import for local reproducibility. The original engineering report is unchanged.
