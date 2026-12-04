"""Audit saved registered-depot metrics, without training or activating models."""
import json
from pathlib import Path
from validation_common import root,output,stage,save,plt
import pandas as pd

def main():
    stage('1. Select one organisation depot_versions folder (local, authorised data only)')
    from tkinter import Tk,filedialog
    w=Tk(); w.withdraw(); selected=filedialog.askdirectory(initialdir=root()/'.app_state',title='Select your organisation depot_versions folder'); w.destroy()
    if not selected: print('Cancelled'); return
    folder=Path(selected)
    if folder.name!='depot_versions': raise ValueError('Select the depot_versions folder, not the whole application state.')
    audit(folder)

def audit(folder):
    stage('2. Read saved version metadata and validate evaluation scope')
    rows=[]; keys=['MAE (kW)','RMSE (kW)','R²','Breach recall (%)','False alarm ratio (%)','F1-score','Balanced accuracy (%)','Peak-demand MAE (kW)','Training duration (s)']
    for p in sorted(folder.glob('*/**/metadata.json')):
        if p.parent.parent.name not in ('versions','long_versions'): continue
        m=json.loads(p.read_text()); candidate=m.get('candidate_metrics'); family='LSTM 2' if p.parent.parent.name=='long_versions' else 'LSTM 1'
        if not candidate: continue
        stage(f'3. Audit {m.get("depot")} / {family} / {p.parent.name}')
        baseline=m.get('baseline_metrics') or m.get('previous_day_baseline_metrics') or {}
        for label,values in [('Saved candidate',candidate),('Saved baseline',baseline)]:
            if not values: continue
            row=dict(depot=m.get('depot'),family=family,version=p.parent.name,model=label,scope=m.get('evaluation',m.get('trained_on')),observations=values.get('Observations'),model_file_present=(p.parent/'model.keras').is_file())
            row.update({k:values.get(k) for k in keys}); rows.append(row)
    if not rows: print('No saved candidate evaluation found.'); return
    stage('4. Export nine-criteria audit; missing values remain blank')
    out=output('registered_audit'); d=save(rows,out)
    d['label']=d.depot.astype(str)+' '+d.family+' '+d.version+' '+d.model
    for k in keys[:2]:
        v=pd.to_numeric(d[k],errors='coerce'); ax=pd.Series(v.values,index=d.label).dropna().plot.barh(title=k); ax.figure.tight_layout(); ax.figure.savefig(out/(k.split()[0]+'.png')); plt.close(ax.figure)
    print('Saved metadata audit only; no new predictions. Baseline sample counts may differ. Outputs contain depot names: keep private.')
if __name__=='__main__': main()
