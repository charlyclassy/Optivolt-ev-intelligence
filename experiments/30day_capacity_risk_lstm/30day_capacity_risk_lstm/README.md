# Complete 30-day capacity-risk LSTM — ordered workflow

This is the full shared nine-depot capacity-risk experiment, with the steps
presented in the same execution order as the main short-term forecasting script.
The changes are explanatory headings/comments and layout of configuration; the
model architecture, chronological splitting, target construction and training
hyperparameters have not been changed.

## Full experiment (VS Code Run Python File)

Open `train_90day_daily_resolution_lstm.py` and click **Run Python File**.
Requires dependencies in `requirements.txt`. It reads nine CSVs from `data/`,
trains a shared LSTM, evaluates the held-out blocks, exports results to
`rerun_outputs/`, and generates Figures 7.8 and 7.9 in
`rerun_outputs/report_figures/`. This full training run has not been tested in
this package; newly trained predictions may differ from the report's saved run.

## Recreate figures from saved experiment

`python train_90day_daily_resolution_lstm.py --figures-only`

This command uses `rerun_outputs/heldout_comparison.csv` if it exists, otherwise
the packaged `heldout_comparison.csv`. It writes PNGs to `report_figures/`.
The saved CSV reproduces TP=27, FN=3, FP=1, TN=5, recall=90%, and
precision=96.4%. This mode has been tested successfully.

## Ordered steps

1. Imports and settings
2. Load original datasets
3. Clean and validate complete days
4. Chronological splitting
5. Daily features and forecast labels
6. Training-only standardisation
7. Train shared LSTM
8. Select validation cutoff
9. Held-out evaluation
10. Save model and evidence
11. Generate report figures

The threshold of 17 kW is illustrative, not a verified depot import limit.
This script predicts exceedance risk for four periods over 30 days; it is
separate from the direct 30-day numerical load forecast and the portal's
recursive 15-minute forecast.


## VS Code execution update
Open the Python script and choose Run Python File (or Ctrl+F5). No arguments required. `verify_forecasting_results.py` in the forecasting folder recalculates archived augmented results (5,616 rows), not the original portal comparison. `optivolt_experiment.py` performs fresh experimental training using the bundled sibling capacity-risk data folder; it is not a deployed-model audit. Direct 30-day target windows now cannot cross split boundaries; results may differ or training may stop if a split is insufficient. Persistence training duration is not applicable. The historical risk training script remains a separate classifier, not portal LSTM 2. Fresh training defaults to TensorFlow-backed Keras and saves in timestamped `new_runs` folders. Verification scripts do not retrain. No hybrid or registered-model backtest is claimed by these historical scripts.
