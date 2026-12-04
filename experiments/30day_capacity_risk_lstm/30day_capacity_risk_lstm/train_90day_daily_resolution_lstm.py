#!/usr/bin/env python3
"""30-DAY CAPACITY-RISK LSTM — COMPLETE REPRODUCIBLE EXPERIMENT

Section 7.5 of the Engineering Project Report.

EXPERIMENT WORKFLOW — in execution order, matching the main forecasting script
  STEP 01 — Import dependencies and configure the experiment
  STEP 02 — Load the original nine-depot demand datasets
  STEP 03 — Clean, validate and audit complete 15-minute demand days
  STEP 04 — Split each depot chronologically (training / validation / test)
  STEP 05 — Engineer daily features and build 90-day input / 30-day target windows
  STEP 06 — Standardise inputs using training windows only
  STEP 07 — Define and train the shared nine-depot capacity-risk LSTM
  STEP 08 — Select the warning probability cutoff from validation data
  STEP 09 — Evaluate held-out risk blocks and comparison baselines
  STEP 10 — Export trained model, predictions and evaluation evidence
  STEP 11 — Generate Figures 7.8 and 7.9 from the evaluation results


This predicts exceedance risk for four blocks in the next 30 days

USAGE (from this script's directory):
         python train_90day_daily_resolution_lstm.py
      Runs the original training/evaluation experiment, saves results in
      rerun_outputs/, then generates report figures from the new predictions.

Requires matplotlib/numpy for plotting. Training additionally requires pandas,
Keras and a suitable Keras backend. The illustrative 17 kW threshold is not a
verified depot import limit. New training runs may differ from saved results.
"""
# =============================================================================
# STEP 01 — IMPORT DEPENDENCIES AND CONFIGURE THE EXPERIMENT
# =============================================================================
# One entry point for complete training (Run Python File) and figures-only mode.
from pathlib import Path
import sys
# The plotting imports are above the Keras imports so that --figures-only
# works without initialising or retraining a neural network.
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

DEPOTS=['Bexleyheath','Camden','Dartford','Islington','Mount Pleasant','Orpington','Premier Park','Victoria','Whitechapel']
FIGURE_BLOCKS=['days 1-7','days 8-14','days 15-21','days 22-30']
LABELS=['Days 1–7','Days 8–14','Days 15–21','Days 22–30']
KINDS=['Correct warning','Missed exceedance','False warning','Correctly withheld warning']
COLORS={'Correct warning':'#cfe9da','Missed exceedance':'#f3d7d4','False warning':'#fce7bf','Correctly withheld warning':'#e0e7f0'}
DARK={'Correct warning':'#145a3f','Missed exceedance':'#9c2727','False warning':'#925400','Correctly withheld warning':'#263f59'}
BARCOL={'Correct warning':'#07848b','Missed exceedance':'#d85d4e','False warning':'#e1a326','Correctly withheld warning':'#9db5b9'}

# =============================================================================
# SUPPORTING FIGURE FUNCTIONS — CALLED IN STEP 11 (OR --figures-only MODE)
# =============================================================================
# These definitions do not execute training or plotting when first encountered.
# They validate and draw 36 held-out outcomes when called later.
def outcome(actual, warned):
    return ('Correct warning' if warned else 'Missed exceedance') if actual else ('False warning' if warned else 'Correctly withheld warning')

def generate_report_figures(csv_path: Path, output_dir: Path):
    with csv_path.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=36: raise ValueError(f'Expected exactly 36 evaluation blocks, got {len(rows)}')
    data={}
    for r in rows:
        depot=r['depot'];block=r['block'].lower().strip()
        if depot not in DEPOTS or block not in FIGURE_BLOCKS:raise ValueError(f'Unexpected depot/block: {depot}, {block}')
        key=(depot,block)
        if key in data:raise ValueError(f'Duplicate depot/block: {key}')
        actual=int(r['actual']);warned=int(r['lstm_warn']);prob=float(r['lstm_prob'])
        if actual not in (0,1) or warned not in (0,1) or not 0<=prob<=1:raise ValueError(f'Invalid value {r}')
        data[key]=(outcome(actual,warned),prob)
    if len(data)!=36: raise ValueError('Missing depot/block values')
    counts={k:sum(v[0]==k for v in data.values()) for k in KINDS}
    tp,fn,fp,tn=(counts[k] for k in KINDS)
    risk_mae=sum(abs(float(r['lstm_prob'])-int(r['actual'])) for r in rows)/len(rows)
    brier=sum((float(r['lstm_prob'])-int(r['actual']))**2 for r in rows)/len(rows)
    recall=tp/(tp+fn);precision=tp/(tp+fp)
    output_dir.mkdir(parents=True,exist_ok=True)

    # =========================================================================
    # FIGURE 7.8 — NINE-DEPOT VALIDATION GRID
    # =========================================================================
    # Every coloured cell is derived from actual vs LSTM-warning evidence.
    # Figure 7.8: 9 x 4 observations + probabilities.
    fig,ax=plt.subplots(figsize=(16.4,8.7),dpi=180)
    fig.patch.set_facecolor('white');ax.set_facecolor('white')
    fig.subplots_adjust(left=.205,right=.985,bottom=.16,top=.77)
    for i,depot in enumerate(DEPOTS):
        for j,block in enumerate(FIGURE_BLOCKS):
            label,prob=data[(depot,block)]
            ax.add_patch(Rectangle((j-.47,i-.43),.94,.86,facecolor=COLORS[label],edgecolor='white',linewidth=1.6))
            if label=='Correct warning': status='Detected'
            elif label=='Missed exceedance': status='Missed'
            elif label=='False warning': status='False warning'
            else: status='No exceedance'
            ax.text(j,i-.12,status,ha='center',va='center',fontsize=13.8,weight='bold',color=DARK[label])
            ax.text(j,i+.20,f'LSTM risk {prob:.0%}',ha='center',va='center',fontsize=11.8,color='#263745')
    ax.set_xlim(-.51,3.51);ax.set_ylim(8.48,-.52)
    ax.set_xticks(range(4),LABELS,fontsize=14.5,weight='bold')
    ax.xaxis.tick_top()
    ax.set_yticks(range(9),DEPOTS,fontsize=13.3,weight='bold')
    ax.tick_params(axis='both',length=0,pad=8)
    for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('LSTM — 30-day capacity-exceedance validation',x=.585,y=.975,fontsize=22,weight='bold')
    fig.text(.585,.925,'Predicted versus observed exceedance above the illustrative 17 kW threshold',ha='center',fontsize=12.4,color='#354f65')
    handles=[Patch(facecolor=COLORS[k],label=k) for k in KINDS]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.59,.075),ncol=4,frameon=False,fontsize=11.5)
    fig.text(.59,.035,f'{tp} of {tp+fn} exceedance blocks detected  •  {fn} missed  •  {fp} false warning  •  {tn} correctly unflagged',ha='center',fontsize=11.7,color='#23445a',weight='bold')
    f78=output_dir/'Figure_7_8_LSTM_30day_capacity_exceedance_validation.png'
    fig.savefig(f78,dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.2)
    plt.close(fig)

    # =========================================================================
    # FIGURE 7.9 — CAPACITY-WARNING CLASSIFICATION OUTCOMES
    # =========================================================================
    # TP/FN/FP/TN counts and probability MAE are computed from the same CSV.
    # Figure 7.9: stacked count bars and summary statistics.
    fig,ax=plt.subplots(figsize=(16.4,8.65),dpi=180)
    fig.patch.set_facecolor('white');ax.set_facecolor('white')
    fig.subplots_adjust(left=.275,right=.958,bottom=.30,top=.73)
    yvals=[1,0];h=.53
    ax.barh(1,tp,height=h,color=BARCOL['Correct warning'])
    ax.barh(1,fn,height=h,left=tp,color=BARCOL['Missed exceedance'])
    ax.barh(0,tn,height=h,color=BARCOL['Correctly withheld warning'])
    ax.barh(0,fp,height=h,left=tn,color=BARCOL['False warning'])
    ax.text(tp/2,1,f'{tp} detected',ha='center',va='center',color='white',weight='bold',fontsize=15)
    ax.text(tp+fn/2,1,f'{fn} missed',ha='center',va='center',color='white',weight='bold',fontsize=12)
    ax.text(tn/2,0,f'{tn} correct',ha='center',va='center',color='white',weight='bold',fontsize=13)
    ax.annotate(f'{fp} false warning',xy=(tn+fp*.75,0),xytext=(8.2,0),ha='left',va='center',weight='bold',color='#845100',fontsize=12,arrowprops=dict(arrowstyle='-',color='#845100',lw=1.6))
    ax.set_xlim(0,30.5);ax.set_ylim(-.65,1.65)
    ax.set_yticks([1,0],['Actual exceedance\n30 forecast periods','No actual exceedance\n6 forecast periods'],fontsize=14)
    ax.set_xticks(np.arange(0,31,5));ax.tick_params(axis='x',labelsize=12,length=0,pad=10);ax.tick_params(axis='y',length=0,pad=10)
    ax.grid(axis='x',color='#dfe5e9',linewidth=.8);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_xlabel('Number of held-out 30-day forecast blocks (36 total)',fontsize=14,labelpad=15)
    fig.suptitle('LSTM — 30-day planning-threshold warning outcomes',fontsize=22,weight='bold',y=.965)
    fig.legend(handles=[Patch(color=BARCOL[k],label=k) for k in KINDS],loc='upper center',bbox_to_anchor=(.5,.88),ncol=4,frameon=False,fontsize=12)
    fig.text(.5,.155,f'Recall: {tp} / {tp+fn} = {recall:.1%}    |    Precision: {tp} / {tp+fp} = {precision:.1%}    |    Probability MAE: {risk_mae:.3f}',ha='center',weight='bold',fontsize=15,color='#173047')
    fig.text(.5,.105,'Nine depots × four future periods. Retrospective historical evaluation; 17 kW is illustrative.',ha='center',fontsize=11.5,color='#344b5b')
    f79=output_dir/'Figure_7_9_LSTM_30day_capacity_warning_outcomes.png'
    fig.savefig(f79,dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.2)
    plt.close(fig)
    print('Created:',f78,'\nCreated:',f79)
    print('Verified figures from data:',{'TP':tp,'FN':fn,'FP':fp,'TN':tn,'recall':recall,'precision':precision,'probability_MAE':risk_mae,'Brier':brier})
    return f78,f79


# =============================================================================
# OPTIONAL FIGURES-ONLY SHORTCUT — SKIP MODEL TRAINING WHEN REQUESTED
# =============================================================================
# If requested, generate figures from the last saved evaluation and stop BEFORE
# importing Keras, so plotting is possible on machines without the ML environment.
def _figure_only_entrypoint():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures-only', action='store_true', help='Regenerate Figures 7.8/7.9 from saved predictions without training.')
    parser.add_argument('--csv', type=Path, default=None, help='Path to heldout_comparison.csv (for --figures-only).')
    parser.add_argument('--output-dir', type=Path, default=None, help='Where to save generated PNGs.')
    args = parser.parse_args()
    if args.figures_only:
        folder = Path(__file__).resolve().parent
        candidates = [folder/'rerun_outputs'/'heldout_comparison.csv', folder/'heldout_comparison.csv']
        csv_file = args.csv or next((p for p in candidates if p.exists()), None)
        if csv_file is None or not csv_file.exists():
            parser.error('No heldout_comparison.csv found. Provide --csv or run training first.')
        target = args.output_dir or folder/'report_figures'
        generate_report_figures(csv_file, target)
        sys.exit(0)
    if args.csv is not None or args.output_dir is not None:
        parser.error('--csv and --output-dir are available with --figures-only only')

if __name__ == '__main__':
    _figure_only_entrypoint()

# =============================================================================
# STEP 01 (CONTINUED) — SET PLANNING THRESHOLD, WINDOWS AND RANDOM SEEDS
# =============================================================================
# The 17 kW threshold is an illustrative planning threshold, NOT a verified
# physical connection limit. A 90-day history predicts four future risk blocks.
ROOT=Path(__file__).resolve().parent/'data' 
OUT=Path(__file__).resolve().parent/'new_runs'/time.strftime('%Y%m%d_%H%M%S')
OUT.mkdir(parents=True,exist_ok=True)
DEPOTS=['Bexleyheath','Camden','Dartford','Islington','Mount Pleasant','Orpington','Premier Park','Victoria','Whitechapel']
CAP=17.;LB=90;H=30;BLOCKS=[(0,7),(7,14),(14,21),(21,30)];SEED=2032


# =============================================================================
# STEP 02 — LOAD THE ORIGINAL NINE DEPOT DEMAND DATASETS
# =============================================================================
# The following training and evaluation procedure is retained from the original
# capacity-risk experiment. Each CSV must contain timestamp and demand_kw.
import os
os.environ.setdefault('KERAS_BACKEND','tensorflow')
os.environ['OMP_NUM_THREADS']='3'
import sys,json,random,time
from pathlib import Path
import numpy as np,pandas as pd
import keras
from keras import layers,ops
random.seed(SEED);np.random.seed(SEED);keras.utils.set_random_seed(SEED)
print("STEP 01–03 — Configuration, loading and cleaning historical data", flush=True)
# The loader reads each original CSV. The cleaning and audit operations in
# STEP 03 are applied before any train/validation/test boundaries are set.
def load_days(csv_path):
    # =====================================================================
    # STEP 03 — CLEAN, VALIDATE AND AUDIT COMPLETE 15-MINUTE DEMAND DAYS
    # =====================================================================
    # The input has 15-minute electricity-demand observations. Coerce invalid
    # demand values to NaN, discard invalid timestamps, keep the latest duplicate
    # timestamp, sort in time order and resample to a regular 15-minute grid.
    # Only full days with exactly 96 numeric readings are eligible for modelling.
    # The longest contiguous run must contain at least 210 complete days.
    # This is an input-integrity check; it does not fill gaps with invented loads.
    frame = pd.read_csv(csv_path, parse_dates=['timestamp'])
    frame['demand_kw'] = pd.to_numeric(frame['demand_kw'], errors='coerce')
    series = (frame.dropna(subset=['timestamp'])
              .drop_duplicates('timestamp', keep='last')
              .set_index('timestamp')['demand_kw'].sort_index())
    series = series.resample('15min').mean()
    day_counts = series.resample('D').count()
    complete_days = day_counts[day_counts == 96].index
    if len(complete_days) < 210:
        raise ValueError('Insufficient complete days')
    groups = (complete_days.to_series().diff().dt.days.ne(1)).cumsum()
    blocks = [g.index for _, g in complete_days.to_series().groupby(groups)]
    block = max(blocks, key=len)
    if len(block) < 210:
        raise ValueError('Insufficient uninterrupted complete-day block')
    values = series.loc[block[0]:block[-1] + pd.Timedelta(days=1) - pd.Timedelta(minutes=15)]
    return values.to_numpy(dtype='float32').reshape(-1, 96), block

# =============================================================================
# STEP 04 — SPLIT EACH DEPOT CHRONOLOGICALLY (70% / 15% / 15%)
# =============================================================================
# The split is chronological within each depot's cleaned sequence. The
# 90-day inputs always precede the prediction origin, and forecast targets
# cannot cross the boundary between training, validation and test periods.
Xs=[];Rs=[];Ys=[];Spl=[];Meta=[];Base=[];stats={}
for depot in DEPOTS:
    print(f"STEP 04–05 — {depot}: preprocessing, chronological split and features", flush=True)
    arr,dates=load_days(ROOT/f'UKPN_OptimisePrime_{depot.replace(" ","_")}.csv')
    arr=np.asarray(arr,dtype=np.float32);dates=pd.DatetimeIndex(dates)
    # STEP 04 — CHRONOLOGICAL SPLITTING BY DAY (NO RANDOM SHUFFLING)
    # Boundaries are based on the cleaned complete-day sequence for this depot.
    # A forecast's FULL 30-day target horizon must belong to one split:
    # training if last target day is before tc; validation only when both the
    # origin and last target day are within [tc, vc); test from vc onward.
    # Crossing windows are deliberately excluded. Historical 90-day inputs
    # may precede the target split; they contain only information available
    # before each forecast origin.
    n=len(arr);tc=int(n*.7);vc=int(n*.85)
    # STEP 05 — ENGINEER DAILY FEATURES AND 90-DAY / 30-DAY WINDOWS
    # Eight daily features per history day plus ten recent-demand features.
    # The daily feature scaling uses the original TRAINING days only.
    # Four binary targets cover days 1–7, 8–14, 15–21 and 22–30.
    train=arr[:tc].reshape(-1);scale=max(float(np.percentile(train,95)),1.)
    peak=arr.max(1);dow=np.asarray(dates.dayofweek)
    f=np.stack([np.log1p(arr.mean(axis=1)/scale),np.log1p(peak/scale),
       np.log1p(np.percentile(arr,95,axis=1)/scale),(arr>CAP).mean(axis=1),
       (arr>CAP*.8).mean(axis=1),np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
       np.full(n,CAP/scale,dtype=np.float32)],axis=1).astype(np.float32)
    stats[depot]={'days':n,'train_cut':tc,'val_cut':vc,'training_only_p95':scale}
    for origin in range(LB,n-H+1):
        last=origin+H-1
        if last<tc:split='train'
        elif origin>=tc and last<vc:split='validation'
        elif origin>=vc:split='test'
        else:continue
        hist=peak[origin-LB:origin]
        recent=np.array([
           float(np.any(hist[-7:]>CAP)),float(np.mean(hist[-7:]>CAP)),
           float(np.mean(hist[-14:]>CAP)),float(np.mean(hist[-30:]>CAP)),
           float(np.log1p(np.max(hist[-7:])/scale)),
           float(np.log1p(np.max(hist[-30:])/scale)),
           float(np.log1p(np.mean(hist[-7:])/scale)),
           float(np.log1p(np.mean(hist[-30:])/scale)),
           float((np.mean(hist[-7:])-np.mean(hist[-30:]))/scale),
           float(CAP/scale)],dtype=np.float32)
        x=f[origin-LB:origin]  # retain daily granularity (90,8), unlike old 18 five-day averages
        y=np.array([float(peak[origin+a:origin+b].max()>CAP) for a,b in BLOCKS],dtype=np.float32)
        base=np.array([float(np.any(hist[-7:]>CAP))]*4,dtype=np.float32)
        Xs.append(x);Rs.append(recent);Ys.append(y);Spl.append(split);Meta.append((depot,str(dates[origin].date())));Base.append(base)
X=np.stack(Xs);R=np.stack(Rs);Y=np.stack(Ys);B=np.stack(Base);S=np.array(Spl);Meta=np.array(Meta,dtype=object)
masks={s:S==s for s in ('train','validation','test')}
# =============================================================================
# STEP 06 — STANDARDISE INPUTS USING TRAINING WINDOWS ONLY
# =============================================================================
# Validation and held-out test examples are never used to fit scalers.
print('STEP 06 — Training-only scaling; window counts:', {k:int(v.sum()) for k,v in masks.items()}, flush=True)
xm=X[masks['train']].mean((0,1));xs=np.maximum(X[masks['train']].std((0,1)),.01)
rm=R[masks['train']].mean(0);rs=np.maximum(R[masks['train']].std(0),.01)
X=(X-xm)/xs;R=(R-rm)/rs
# Mild weighting of missed exceedances in training: separate from validation/test selection
# =============================================================================
# STEP 07 — DEFINE AND TRAIN THE SHARED DAILY-RESOLUTION LSTM
# =============================================================================
# This is a four-output sigmoid model, not a direct 2,880-value load forecast.
# The mild positive weighting is applied only to the training loss.
pos_weight=np.float32(1.25)
def loss(y_true,y_pred):
    p=ops.clip(y_pred,1e-6,1.-1e-6)
    return ops.mean(-(pos_weight*y_true*ops.log(p)+(1-y_true)*ops.log(1-p)),axis=-1)
inputs=keras.Input((LB,8),name='daily_history');ri=keras.Input((10,),name='recent_demand')
z=layers.LSTM(24,dropout=.10)(inputs)
z=layers.Concatenate()([z,ri]);z=layers.Dense(24,activation='relu')(z)
z=layers.Dropout(.10)(z);output=layers.Dense(4,activation='sigmoid')(z)
model=keras.Model([inputs,ri],output)
model.compile(optimizer=keras.optimizers.Adam(.0008),loss=loss)
cb=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=True)]
print("STEP 07 — Training historical capacity-risk classifier", flush=True)
history=model.fit([X[masks['train']],R[masks['train']]],Y[masks['train']],
 validation_data=([X[masks['validation']],R[masks['validation']]],Y[masks['validation']]),
 epochs=22,batch_size=128,shuffle=False,verbose=2,callbacks=cb)
pv=model.predict([X[masks['validation']],R[masks['validation']]],verbose=0)
pt=model.predict([X[masks['test']],R[masks['test']]],verbose=0)
# =============================================================================
# STEP 08 — SELECT THE WARNING CUTOFF ON VALIDATION DATA ONLY
# =============================================================================
# No held-out test labels are used for threshold selection.
def counts(truth,pred):
    y=np.asarray(truth,dtype=bool).ravel();p=np.asarray(pred,dtype=bool).ravel()
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,recall=round(tp/(tp+fn),4) if tp+fn else None,
     precision=round(tp/(tp+fp),4) if tp+fp else None,
     balanced_accuracy=round((tp/(tp+fn)+tn/(tn+fp))/2,4) if tp+fn and tn+fp else None,
     f1=round(2*tp/(2*tp+fp+fn),4) if 2*tp+fp+fn else None)
print("STEP 08 — Validation-only warning cutoff", flush=True)
rank=[(float(t),counts(Y[masks['validation']],pv>=t)) for t in np.arange(.20,.851,.025)]
cutoff,vm=max(rank,key=lambda r:(r[1]['balanced_accuracy'] if r[1]['balanced_accuracy'] is not None else -1,r[1]['f1'] or -1,-r[1]['FP']))
# =============================================================================
# STEP 09 — EVALUATE HELD-OUT OUTCOMES AND COMPARISON BASELINES
# =============================================================================
# The primary comparison uses one selected first held-out origin per depot:
# nine depots x four 30-day sub-periods = 36 binary classification outcomes.
# Overlapping held-out origins are reported separately and are not independent.
test_global=np.flatnonzero(masks['test']);first_idx=np.array([next(i for i in test_global if Meta[i,0]==depot) for depot in DEPOTS]);lookup={g:i for i,g in enumerate(test_global)};first_local=np.array([lookup[i] for i in first_idx])
comparison={'model':'Shared nine-depot 90-day DAILY-resolution LSTM with recent signals, four forecast blocks',
 'history_days':LB,'forecast_days':H,'threshold_kw':CAP,'feature_normalization':'Training only',
 'train_windows':int(masks['train'].sum()),'validation_windows':int(masks['validation'].sum()),
 'test_overlapping_origins':int(masks['test'].sum()),'cutoff_from_validation_only':cutoff,'validation':vm,
 'primary_first_heldout_month_per_depot':{'lstm':counts(Y[first_idx],pt[first_local]>=cutoff),
 'previous_week_rule':counts(Y[first_idx],B[first_idx]),
 'always_warn':counts(Y[first_idx],np.ones_like(Y[first_idx]))},
 'secondary_overlapping_test_origins':{'lstm':counts(Y[masks['test']],pt>=cutoff),
 'previous_week_rule':counts(Y[masks['test']],B[masks['test']])},
 'caveat':'Exploratory, previously examined test periods; 36 forecast block outcomes mostly positive and not independent; common illustrative threshold, not true depot limits. Model predicts weekly exceedance risk not 15-min forecast.',
 'training_epochs':len(history.history['loss'])}
print("STEP 09–10 — Held-out evaluation and export", flush=True)
rows=[]
for gi,li in zip(first_idx,first_local):
    for j,(a,b) in enumerate(BLOCKS):
        rows.append(dict(depot=Meta[gi,0],forecast_start=Meta[gi,1],block=f'days {a+1}-{b}',
            actual=int(Y[gi,j]),lstm_prob=float(pt[li,j]),lstm_warn=int(pt[li,j]>=cutoff),previous_week=int(B[gi,j])))
# =============================================================================
# STEP 10 — SAVE MODEL OUTPUTS AND REPRODUCIBLE EVALUATION EVIDENCE
# =============================================================================
# Output includes predictions, model weights, scalers, training history,
# dataset statistics and the validation-selected probability cutoff.
pd.DataFrame(rows).to_csv(OUT/'heldout_comparison.csv',index=False)
pd.DataFrame(history.history).to_csv(OUT/'training_history.csv',index=False)
np.savez(OUT/'scalers.npz',sequence_mean=xm,sequence_std=xs,recent_mean=rm,recent_std=rs)
(OUT/'depot_stats.json').write_text(json.dumps(stats,indent=2))
(OUT/'results.json').write_text(json.dumps(comparison,indent=2))
model.save(OUT/'shared_daily_resolution_lstm.keras')
print('RESULT',json.dumps(comparison,indent=2))

# =============================================================================
# STEP 11 — GENERATE REPORT FIGURES AFTER TRAINING
# =============================================================================
# Use new predictions for new training runs; figures-only uses stored results.
# Export Figures 7.8 and 7.9 from the current run's held-out predictions.
print("STEP 11 — Generating report figures", flush=True)
generate_report_figures(OUT / "heldout_comparison.csv", OUT / "report_figures")
