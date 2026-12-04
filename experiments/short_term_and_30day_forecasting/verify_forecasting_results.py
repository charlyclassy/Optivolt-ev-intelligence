"""Run normally in VS Code: recalculate archived metrics without training."""
# STEP 01 — IMPORTS AND CONFIGURATION
from pathlib import Path
from datetime import datetime
import pandas as pd
from optivolt_experiment import calculate_metrics, plot_comparison, MODEL_COLS
ROOT=Path(__file__).resolve().parent

def find_results():
    required = ('short_term_test_predictions.csv', 'short_term_model_comparison.csv')
    runs = ROOT / 'new_runs'
    candidates = sorted((p for p in runs.glob('*') if p.is_dir() and p.name[:8].isdigit()), reverse=True)
    for run in candidates:
        tables = run / 'tables'
        if all((tables / name).is_file() for name in required) and (tables / '30day_all_depots_test_metrics.csv').is_file():
            return tables
    if all((ROOT / 'tables' / name).is_file() for name in required):
        return ROOT / 'tables'
    raise FileNotFoundError(f'No complete saved experiment or archived prediction pair found under {ROOT}.')

def main():
    # STEP 02 — LOAD SAVED HELD-OUT PREDICTIONS
    print("STEP 02 — Loading archived predictions and recorded training times", flush=True)
    source = find_results()
    print(f'Using saved results: {source}', flush=True)
    pred=pd.read_csv(source/'short_term_test_predictions.csv')
    old=pd.read_csv(source/'short_term_model_comparison.csv')
    # STEP 03 — VALIDATE PAIRED OBSERVATIONS (NO NEW SPLIT OR TRAINING)
    cols=['actual_kw',*MODEL_COLS.values()]
    if not pred[cols].apply(pd.to_numeric,errors='coerce').notna().all().all():
        raise ValueError('Invalid paired predictions')
    print(f"STEP 03 — {len(pred):,} paired held-out rows; saved experiment", flush=True)
    out=ROOT/'new_runs'/('verification_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out / 'input_source.txt').write_text(str(source), encoding='utf-8')
    # STEP 04 — NINE EVALUATION CRITERIA
    times=dict(zip(old.Model,old.TrainingSeconds)); times.pop('Previous-day same-time',None)
    print('STEP 04 — Recalculate nine criteria',flush=True)
    result=calculate_metrics(pred,times,17.,out)
    print(result.to_string(index=False),flush=True)
    # STEP 05 — COMPARISON AND PLOTS
    print('STEP 05 — Generate comparison figures and winner scorecard',flush=True)
    plot_comparison(result,out,out)
    print('Completed:',out,flush=True)

if __name__=='__main__': main()
