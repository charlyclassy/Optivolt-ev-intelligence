"""7/14-day held-out hybrid backtest using the actual repository forecast functions."""
import json, hashlib, time
import numpy as np
import pandas as pd
from validation_common import root,output,stage,save,source_function,plt
from validation_metrics import metrics

# 1. Configuration: depot with a recorded chronological holdout cutoff.
DEPOT='Premier Park'; CAPACITY=70.; HORIZONS=(168,336)

def main():
    r=root(); out=output('hybrid'); slug=DEPOT.lower().replace(' ','_'); models=r/'models'
    stage('1. Load model provenance and observed historical data')
    meta=json.loads((models/f'{slug}_metadata.json').read_text()); cutoff=pd.Timestamp(meta['real_test_start'])
    if meta.get('evaluation')!='one-step observed holdout' or meta.get('depot')!=DEPOT: raise ValueError('Unexpected model provenance; verify cutoff before backtesting.')
    data=r/f'UKPN_OptimisePrime_{DEPOT.replace(" ","_")}.csv'; modelpath=models/f'{slug}.keras'; scalerpath=models/f'{slug}_scalers.npz'
    d=pd.read_csv(data); d['timestamp']=pd.to_datetime(d.timestamp); d=d.sort_values('timestamp')
    stage('2. Preprocessing and chronological held-out partition')
    if d.timestamp.duplicated().any(): raise ValueError('Duplicate timestamps')
    s=pd.to_numeric(d.set_index('timestamp').demand_kw,errors='coerce'); s=s.where(s>=0)
    if 'observed' in d: s=s.where(d.set_index('timestamp').observed.astype(str).isin(['1','1.0','True','true']))
    s=s.asfreq('15min'); print('Recorded test start:',cutoff,'; observed intervals:',s.notna().sum())
    stage('3. Load saved model and fitted scalers (no retraining)')
    import tensorflow as tf
    from types import SimpleNamespace
    model=tf.keras.models.load_model(modelpath,compile=False)
    with np.load(scalerpath) as z:
        scalers={k+'_scaler':SimpleNamespace(mean_=z[k+'_mean'],scale_=z[k+'_scale']) for k in ('x','y')}
    ns=dict(np=np,pd=pd,tf=tf,LSTM_LOOKBACK=96,STEPS_PER_HOUR=4,SAMPLING_MINUTES=15)
    source=r/'optivolt_lstm.py'; source_function(source,'_recursive_forecast',ns); hybrid=source_function(source,'_forecast_with_60_day_context',ns)
    results=[]
    for hours in HORIZONS:
        stage(f'4. Feature preparation and {hours//24}-day hybrid inference')
        n=hours*4; windows=[]; start=max(5760,s.index.searchsorted(cutoff)); t=time.perf_counter()
        for i in range(start,len(s)-n+1,n):
            h=s.iloc[i-5760:i]; a=s.iloc[i:i+n]
            if h.notna().sum()<.95*5760 or h.iloc[-1:].isna().any() or h.iloc[-96:].isna().any() or a.isna().any(): continue
            times,p=hybrid(model,h,scalers,hours)
            if not times.equals(a.index): raise ValueError('Forecast/target alignment mismatch')
            b=np.resize(h.iloc[-96:].to_numpy(),n)
            windows.append(pd.DataFrame(dict(origin=a.index[0],timestamp=times,actual=a.to_numpy(),hybrid=p,baseline=b))); print('Evaluated window:',a.index[0],flush=True)
        if not windows: print('No complete eligible windows; no accuracy claim.'); continue
        stage('5. Nine criteria and comparison (training time unavailable)')
        q=pd.concat(windows); q.to_csv(out/f'predictions_{hours}h.csv',index=False)
        for name in ('hybrid','baseline'):
            results.append(dict(hours=hours,method=name,windows=len(windows),**metrics(q.actual,q[name],CAPACITY)))
        ax=windows[0].plot(x='timestamp',y=['actual','hybrid','baseline']); ax.axhline(CAPACITY,ls='--'); ax.figure.tight_layout(); ax.figure.savefig(out/f'{hours}h.png'); plt.close(ax.figure)
        print('Inference/evaluation elapsed seconds:',round(time.perf_counter()-t,2))
    stage('6. Export evidence and provenance')
    (out/'provenance.json').write_text(json.dumps(dict(depot=DEPOT,cutoff=str(cutoff),cutoff_source='saved model metadata; assumes metadata belongs to current weights',sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (data,modelpath,scalerpath,source)},protocol='non-overlapping fully observed targets; latest-observation hybrid only; peak MAE on actual breach intervals'),indent=2))
    if results: save(results,out)
    else: print('No eligible evaluation windows. No metrics produced.')
if __name__=='__main__': main()
