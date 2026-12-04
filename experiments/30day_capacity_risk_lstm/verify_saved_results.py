#!/usr/bin/env python3
"""Verify previously saved nine-depot 30-day LSTM capacity-risk results.
Does NOT train a new model. Uses 36 original held-out depot/forecast-block predictions.
"""
from pathlib import Path
import csv, json
print("STEP 01 — Load archived held-out risk predictions", flush=True)
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'heldout_comparison.csv').open(newline='')))
assert len(rows)==36,(len(rows),'expected 36 block observations')
y=[int(r['actual']) for r in rows]
p=[float(r['lstm_prob']) for r in rows]
w=[int(r['lstm_warn']) for r in rows]
b=[int(r['previous_week']) for r in rows]
print("STEP 02 — Calculate confusion matrices and classification metrics", flush=True)
def matrix(pred):
 tp=sum(a==1 and v==1 for a,v in zip(y,pred));fn=sum(a==1 and v==0 for a,v in zip(y,pred))
 fp=sum(a==0 and v==1 for a,v in zip(y,pred));tn=sum(a==0 and v==0 for a,v in zip(y,pred))
 return {'TP':tp,'FP':fp,'FN':fn,'TN':tn,'recall':tp/(tp+fn),'precision':tp/(tp+fp),'balanced_accuracy':((tp/(tp+fn))+(tn/(tn+fp)))/2}
metrics={'test_blocks':len(rows),'actual_positive_blocks':sum(y),'LSTM':matrix(w),
         'previous_week_rule':matrix(b),
         'probability_MAE':sum(abs(a-t) for a,t in zip(p,y))/len(y),
         'Brier_score':sum((a-t)**2 for a,t in zip(p,y))/len(y)}
print("STEP 03 — Verify against archived results", flush=True)
expected=json.loads((root/'results.json').read_text())['primary_first_heldout_month_per_depot']['lstm']
for key in ('TP','FP','FN','TN'):
 assert metrics['LSTM'][key]==expected[key],(key,metrics['LSTM'][key],expected[key])
assert (metrics['LSTM']['TP'],metrics['LSTM']['FP'],metrics['LSTM']['FN'],metrics['LSTM']['TN'])==(27,1,3,5)
assert round(metrics['probability_MAE'],3)==0.173
assert round(metrics['Brier_score'],3)==0.093
print(json.dumps(metrics,indent=2))
print('Verification complete; original evidence unchanged.')
