"""Evidence-grounded LSTM 1/LSTM 2 held-out evaluation cards.

Scores come from trained, saved per-depot models and their historical holdouts.
Classification threshold is the app's documented default planning threshold,
not an assumed contractual grid limit. No duration is invented for original
training runs without training logs.
"""
from __future__ import annotations
import csv
import html
import io
import json
from pathlib import Path
import math
import hashlib

ROOT = Path(__file__).resolve().parent


def load_evidence(depot: str):
    slug = depot.lower().replace(' ', '_').replace('-', '_')
    paths = [ROOT / 'models' / 'short_term_lstm_evaluation' / f'{slug}.json',
             ROOT / 'models' / 'long_term_lstm' / slug / 'metadata.json']
    try:
        combined = json.loads((ROOT / 'lstm_capacity_evaluations.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        combined = {}
    result = []
    for kind, path in zip(('LSTM 1 · Short-term', 'LSTM 2 · Long-term'), paths):
        try:
            base = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            base = {}
        measured = combined.get(depot, {}).get('short' if kind.startswith('LSTM 1') else 'long', {})
        # Reject stale/accidental data if recalculated error does not agree
        # with the stored evidence for the exact saved model.
        try:
            valid = abs(float(measured['evaluation_mae_kw']) - float(base['test_mae_kw'])) < .02
        except (KeyError, ValueError, TypeError):
            valid = False
        if base.get('model_sha256'):
            try:
                model = ROOT / 'models' / (f'{slug}.keras' if kind.startswith('LSTM 1') else f'long_term_lstm/{slug}/model.keras')
                same = hashlib.sha256(model.read_bytes()).hexdigest() == base['model_sha256']
                if kind.startswith('LSTM 1'):
                    same = same and hashlib.sha256((ROOT / 'models' / f'{slug}_scalers.npz').read_bytes()).hexdigest() == base['scaler_sha256']
                else:
                    same = same and [base['mean'], base['std']] == base['normalization']
                if not same: base, valid = {}, False
                else: valid = valid and measured.get('model_sha256') == base['model_sha256'] and measured.get('scaler_sha256') == base.get('scaler_sha256') and measured.get('normalization') == base.get('normalization')
            except (OSError, KeyError): base, valid = {}, False
        result.append((kind, base, measured if valid else {}))
    return result


def _number(meta, key, suffix='', scale=1.):
    try:
        n = float(meta.get(key)) * scale
        return f'{n:,.3f}{suffix}' if math.isfinite(n) else 'Record unavailable'
    except (TypeError, ValueError):
        return 'Record unavailable'


def metric_rows(base, measured):
    # These are the nine agreed measures, in the agreed order.
    issued = measured.get('risk_tp', 0) + measured.get('risk_fp', 0)
    return [
        ('MAE', _number(base, 'test_mae_kw', ' kW'), 'Average interval error'),
        ('RMSE', _number(base, 'test_rmse_kw', ' kW'), 'Penalises large errors'),
        ('R²', _number(base, 'test_r2'), 'Variance explained'),
        ('F1-score', _number(measured, 'test_f1_score', '%', 100), 'Breach-detection F1'),
        ('Balanced accuracy', _number(measured, 'test_balanced_accuracy', '%', 100), 'Recall and specificity'),
        ('Capacity-breach recall', _number(measured, 'test_breach_recall', '%', 100), 'Detected actual breaches'),
        ('False alarm ratio', 'No alerts issued' if measured and not issued else _number(measured, 'test_false_alarm_ratio', '%', 100), 'False / predicted alarms'),
        ('Peak-demand MAE', _number(base, 'test_peak_error_kw', ' kW'), 'Absolute peak error per forecast window'),
        ('Training duration', 'Not recorded', 'Original model training log unavailable'),
    ]


def render(depot: str, current_capacity_kw=None):
    import streamlit as st
    records = load_evidence(depot)
    if not any(item[1] for item in records):
        st.info('Saved LSTM evaluation records are unavailable for this depot.')
        return
    st.markdown('### LSTM 1 and LSTM 2 · Nine-criteria evaluation')
    st.caption(f'{depot} · Archived held-out actual demand and predictions from each saved model; not a future forecast. The two horizons have different evaluation windows and are not a matched head-to-head test.')
    panels = []
    exports = []
    for name, base, measured in records:
        horizon = '72-hour recursive forecast' if 'LSTM 1' in name else '30-day direct forecast'
        risk_cap = measured.get('risk_capacity_kw')
        subtitle = (f'Capacity-risk scores evaluated at {float(risk_cap):g} kW planning threshold'
                    if risk_cap is not None else 'Capacity-risk scores require matched held-out predictions')
        values = metric_rows(base, measured)
        cells = ''.join(
            '<div class="metric"><div class="name">'+html.escape(label)+'</div>'
            '<div class="value">'+html.escape(value)+'</div>'
            '<div class="detail">'+html.escape(note)+'</div></div>'
            for label, value, note in values
        )
        footer = ''
        if measured:
            footer = ('<div class="foot">Held-out intervals: '+format(measured['risk_evaluated_points'], ',')
                      +' · Actual breaches: '+str(measured['risk_tp']+measured['risk_fn'])
                      +' · Detected: '+str(measured['risk_tp'])
                      +' · False alarms: '+str(measured['risk_fp'])+'</div>')
        markup = ('<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"><style>'
                  '*{box-sizing:border-box}html,body{margin:0;padding:0;background:transparent;font-family:Inter,Arial,sans-serif}'
                  '.panel{background:#17365d;border:1px solid #3478f6;border-top:5px solid #3478f6;border-radius:16px;padding:18px;color:white}'
                  '.title{color:#fff;font-size:20px;font-weight:800}.sub{color:#d2e5fa;font-size:13px;margin-top:7px}'
                  '.scope{color:#bfdaff;font-size:12px;margin-top:9px;margin-bottom:16px}'
                  '.metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}'
                  '.metric{background:#234870;border:1px solid #486c97;padding:13px;border-radius:11px;min-height:103px}'
                  '.name{font-size:12px;font-weight:700;color:#c9dcfa}.value{font-size:19px;font-weight:800;color:#fff;margin-top:7px;overflow-wrap:anywhere}'
                  '.detail{font-size:10px;color:#c9dcfa;margin-top:5px}.foot{color:#d3e5fa;font-size:12px;margin-top:14px}'
                  '@media(max-width:440px){.metrics{grid-template-columns:1fr}.metric{min-height:80px}.value{font-size:18px}}'
                  '</style></head><body><div class="panel"><div class="title">'+html.escape(name)+'</div>'
                  '<div class="sub">'+html.escape("Short-term operational forecasting" if "LSTM 1" in name else "Long-term strategic forecasting")+'</div><div class="scope">'+html.escape(subtitle)+'</div>'
                  '<div class="metrics">'+cells+'</div>'+footer+'</div></body></html>')
        panels.append(markup.split('<body>', 1)[1].split('</body>', 1)[0])
        for label, value, note in values:
            exports.append({'Depot':depot,'Model':name,'Evaluation_horizon':horizon,'Criterion':label,
                            'Result':value,'Notes':note, 'Risk_threshold_kw':risk_cap or '',
                            'Evidence':'Saved model held-out evaluation' if label in ['MAE','RMSE','R²','Peak-demand MAE'] else ('Recomputed saved-model holdout' if measured and label != 'Training duration' else 'Original training log not supplied')})
    st.markdown("""<style>
    .ov-eval-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:12px;margin:4px 0 12px}
    .ov-eval-grid .panel{min-width:0;background:#17365d;border:1px solid #3478f6;border-top:4px solid #3478f6;border-radius:14px;padding:14px;color:#fff}
    .ov-eval-grid .title{font-size:20px;font-weight:800;color:#fff}
    .ov-eval-grid .sub,.ov-eval-grid .scope,.ov-eval-grid .foot{color:#d2e5fa;font-size:12px;margin:5px 0 8px}
    .ov-eval-grid .metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}
    .ov-eval-grid .metric{min-width:0;background:#234870;border:1px solid #486c97;border-radius:9px;padding:9px}
    .ov-eval-grid .name{font-size:12px;font-weight:700;color:#d2e5fa}
    .ov-eval-grid .value{font-size:18px;font-weight:800;color:#fff;overflow-wrap:anywhere}
    .ov-eval-grid .detail{font-size:11px;color:#d2e5fa;line-height:1.35}
    .ov-eval-interpret{border:1px solid #cbd9eb;border-radius:14px;overflow:hidden;margin:8px 0;background:#edf3fa;color:#17365d}
    .ov-eval-interpret header{background:#17365d;color:white;padding:12px 15px;font-weight:800;font-size:18px}
    .ov-eval-interpret .items{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:10px;padding:12px}
    .ov-eval-interpret article{background:white;border:1px solid #d5e0ee;border-radius:10px;padding:12px;font-size:14px;line-height:1.45}
    .ov-eval-interpret .note{padding:0 12px 12px;font-size:12px}
    </style><div class="ov-eval-grid">""" + ''.join(panels) + '</div>', unsafe_allow_html=True)
    interpretations = []
    for name, base, measured in records:
        notes = []
        if not base:
            notes.append("No verified saved evaluation record available.")
        elif isinstance(base.get('test_r2'), (int, float)) and base['test_r2'] < 0:
            notes.append("Negative R²: worse than a constant test-mean prediction.")
        if measured and measured.get('risk_fn', 0) > 0:
            notes.append(f"Missed {measured['risk_fn']:,} actual breach forecast instances; do not rely on this model alone for capacity alerts.")
        if base and base.get('test_peak_error_kw') is None:
            notes.append("Peak-demand error unavailable in the saved record.")
        if not measured:
            notes.append("Matched capacity-risk evidence unavailable.")
        interpretations.append('<article><strong>'+html.escape(name)+'</strong><div style="margin-top:6px">'+html.escape(' '.join(notes) or 'Review the recorded errors and risk scores against operational requirements.')+'</div></article>')
    st.markdown('<div class="ov-eval-interpret"><header>Model Performance Interpretation</header><div class="items">'+''.join(interpretations)+'</div><div class="note">Different forecast horizons are not a matched head-to-head comparison. Overlapping windows can repeat target timestamps.</div></div>', unsafe_allow_html=True)
    with st.expander("How to interpret the nine evaluation criteria"):
        for label, _, note in metric_rows({}, {}):
            st.markdown(f"**{label}:** {note}.")
    st.caption('Risk metrics use the specified historical planning threshold, not a verified contractual limit. “No alerts issued” means the false-alarm ratio denominator is zero; it is not a measured 0% false-alarm rate. Original training durations were not present in the supplied records.')
    with st.expander('Evaluation evidence and threshold details',expanded=False):
        for name, base, measured in records:
            st.markdown(f'**{name}** · '+ ('72-hour recursive evaluation' if 'LSTM 1' in name else '30-day direct evaluation'))
            if measured:
                st.write(f"Capacity threshold {measured['risk_capacity_kw']:g} kW · TP {measured['risk_tp']} · FP {measured['risk_fp']} · FN {measured['risk_fn']} · TN {measured['risk_tn']} · {measured['risk_evaluated_points']:,} intervals")
            else:
                st.write('Missing or unverified matched hold-out predictions.')
        if current_capacity_kw is not None:
            for _, _, measured in records:
                if measured and abs(float(current_capacity_kw) - float(measured['risk_capacity_kw'])) > .001:
                    st.warning('Your current depot capacity differs from the threshold used for these archived risk scores. Generate a fresh risk evaluation for the changed threshold before interpreting them as current.')
                    break
    stream = io.StringIO();out = csv.DictWriter(stream,fieldnames=list(exports[0]));out.writeheader();out.writerows(exports)
    st.download_button('Download LSTM 1 and LSTM 2 nine-criteria evaluation (CSV)',stream.getvalue().encode(),
                       file_name=f'optivolt_{depot.lower().replace(chr(32), chr(95))}_saved_lstm_nine_criteria.csv',mime='text/csv',key='saved_lstm_nine_criteria_export')
