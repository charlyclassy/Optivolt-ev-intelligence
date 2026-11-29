#!/usr/bin/env python3
"""Optivolt: publication-style plots and editable CSV result tables.

Put this script in the folder containing the experiment CSV files and run:
    python optivolt_journal_figures.py
Or pass an input directory:
    python optivolt_journal_figures.py --data results/tables

Outputs: journal_report_output/figures (PNG + SVG) and /tables (CSV).
Uses existing evaluation predictions; does NOT retrain models or alter saved scores.
"""
import argparse
from pathlib import Path
import zipfile
import io
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import ListedColormap

NAVY = '#17375e'; BLUE = '#1767a0'; RED = '#df3338'; GREEN = '#2a9d59'
PURPLE = '#8f64bb'; ORANGE = '#c98339'; GREY = '#7f8c9b'; LIGHT = '#e7edf4'
MODEL_COLS = {'Previous-day same-time': ('baseline_kw', ORANGE, ':'),
              'Random Forest': ('random_forest_kw', GREEN, '--'),
              'XGBoost': ('xgboost_kw', PURPLE, '-.'),
              'LSTM': ('lstm_kw', RED, '-')}
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.titlesize':12,
                     'axes.labelsize':10, 'axes.titleweight':'semibold',
                     'savefig.dpi':300, 'figure.dpi':125,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#8fa0b4','grid.alpha':.22})

def axstyle(ax, grid=True):
    if grid: ax.grid(True, color='#a9b7c8', linewidth=.7, alpha=.3)
    ax.set_axisbelow(True)

def save(fig, out, name):
    fig.savefig(out / (name+'.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out / (name+'.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('   +', name)

def source_path(data, name):
    for folder in [data, data/'tables', data.parent/'tables', Path.cwd(), Path.cwd()/'results'/'tables', Path.cwd()/'optivolt_output'/'tables']:
        p=folder/name
        if p.exists(): return p
    return None

def load(data, name, required=False):
    p=source_path(data, name)
    if p is None:
        msg=f'Skipping outputs needing {name} (file not found).'
        if required: raise FileNotFoundError(msg)
        print('   -',msg)
        return None
    return pd.read_csv(p)

def caption_table(df, out, name):
    df.to_csv(out / (name+'.csv'), index=False, encoding='utf-8-sig')
    print('   + table',name+'.csv')

def historic_series(data):
    """Optional full observed record from a depot CSV or original 30days ZIP."""
    candidates=[data/'UKPN_OptimisePrime_Bexleyheath.csv',data.parent/'UKPN_OptimisePrime_Bexleyheath.csv',Path.cwd()/'UKPN_OptimisePrime_Bexleyheath.csv']
    for p in candidates:
        if p.exists(): return pd.read_csv(p)
    for directory in [data, data.parent, Path.cwd()]:
        for zp in sorted(directory.glob('30days*.zip')):
            try:
                with zipfile.ZipFile(zp) as z:
                    matches=[n for n in z.namelist() if n.endswith('UKPN_OptimisePrime_Bexleyheath.csv')]
                    if matches: return pd.read_csv(io.BytesIO(z.read(matches[0])))
            except (OSError,zipfile.BadZipFile): pass
    return None

def fig_historical(data, out, cap, warn):
    df=historic_series(data)
    if df is None:
        print('   - Full historical plot skipped: provide 30days(1).zip or UKPN_OptimisePrime_Bexleyheath.csv.')
        return
    if not {'timestamp','demand_kw'}.issubset(df): return
    df['timestamp']=pd.to_datetime(df['timestamp'],errors='coerce')
    df['demand_kw']=pd.to_numeric(df['demand_kw'],errors='coerce')
    df=df.dropna(subset=['timestamp','demand_kw']).sort_values('timestamp')
    if df.empty: return
    fig,ax=plt.subplots(figsize=(12.5,4.6),constrained_layout=True)
    ax.plot(df.timestamp,df.demand_kw,color=BLUE,lw=.65,label='Observed demand')
    ax.axhline(warn,color=ORANGE,lw=1.2,ls='--',label=f'Warning ({warn:g} kW)')
    ax.axhline(cap,color=RED,lw=1.2,ls='--',label=f'Planning threshold ({cap:g} kW)')
    pk=df.loc[df.demand_kw.idxmax()]
    ax.scatter([pk.timestamp],[pk.demand_kw],c=RED,s=43,marker='D',zorder=6,label=f'Peak ({pk.demand_kw:.1f} kW)')
    ax.annotate(f'Peak {pk.demand_kw:.1f} kW\n{pk.timestamp:%d %b %Y %H:%M}',xy=(pk.timestamp,pk.demand_kw),xytext=(20,-35),textcoords='offset points',fontsize=8,color=NAVY,arrowprops={'arrowstyle':'->'},bbox={'boxstyle':'round,pad=.3','fc':'white','ec':'#c2d0de'})
    ax.set(title='Bexleyheath — Historical observed electricity demand',xlabel='Date',ylabel='Demand (kW)')
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.03),ncol=4,frameon=False,fontsize=8)
    axstyle(ax);save(fig,out,'01_historical_demand_profile')

def fig_split(data, out):
    counts=load(data,'short_term_training_data_counts.csv')
    pred=load(data,'short_term_test_predictions.csv')
    if counts is None or pred is None: return
    try:
        sel=counts[counts['Stage'].astype(str).str.contains('Chronological split',case=False)]
        n=dict(zip(sel.Dataset.astype(str).str.lower(),sel.Count.astype(int)))
        train=n['real training'];val=n['real validation'];test=n['real test']
        start=pd.to_datetime('2021-07-01')
        last=pd.to_datetime(pred.timestamp).max()+pd.Timedelta(minutes=15)
        first_test=pd.to_datetime(pred.timestamp).min()
        val_start=first_test-pd.Timedelta(minutes=15*val)
        train_start=val_start-pd.Timedelta(minutes=15*train)
        # Derive boundary from actual last test timestamp and recorded interval counts.
        if abs((last-first_test).total_seconds()/900-test)>1: warnings.warn('Test timestamps do not cover recorded total slots. Split labels may not match full history.')
        left=train_start
        dates=[left,val_start,first_test,last]
        nums=[train,val,test]; names=['Training','Validation','Held-out test'];colors=['#cde4f2','#fbd7b6','#cce7d2']
    except Exception as exc:
        print('   - Timeline skipped:',exc);return
    fig,ax=plt.subplots(figsize=(11.5,3.8),constrained_layout=True)
    for i in range(3):
        ax.axvspan(dates[i],dates[i+1],alpha=.85,color=colors[i]); ax.text(dates[i]+(dates[i+1]-dates[i])/2,.52,f'{names[i]}\n{nums[i]:,} readings',ha='center',va='center',fontweight='bold',fontsize=10,bbox={'facecolor':'white','edgecolor':'#8193a2','boxstyle':'round,pad=.4'})
    for d in dates[1:3]:ax.axvline(d,color=BLUE,lw=1.1,ls='--')
    ax.set_ylim(0,1);ax.set_yticks([]);ax.set(title='Bexleyheath — Chronological development and final test split',xlabel='Date')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'));save(fig,out,'02_chronological_data_split')
    caption_table(pd.DataFrame({'Partition':names,'15-minute readings':nums,'Start':[str(d)[:16] for d in dates[:-1]],'End exclusive':[str(d)[:16] for d in dates[1:]]}),out.parent/'tables','02_data_partitions')

def fig_24h(data,out):
    d=load(data,'short_term_24hour_absolute_errors.csv')
    if d is None: return
    d['timestamp']=pd.to_datetime(d.timestamp)
    fig,(a,b)=plt.subplots(2,1,figsize=(12.4,7),sharex=True,gridspec_kw={'height_ratios':[1.35,1]},constrained_layout=True)
    a.plot(d.timestamp,d.actual_kw,color='#171b1e',lw=2.1,label='Actual demand')
    for name,(col,color,style) in MODEL_COLS.items():
        a.plot(d.timestamp,d[col],c=color,ls=style,lw=1.5,label=name)
        err=np.abs(d.actual_kw-d[col]);b.plot(d.timestamp,err,c=color,ls=style,lw=1.5,label=f'{name} (MAE {err.mean():.2f} kW)')
    a.set(title=f'Bexleyheath — Held-out demand: {d.timestamp.min():%d %B %Y}',ylabel='Demand (kW)')
    b.set(ylabel='Absolute error (kW)',xlabel='Historical test timestamp')
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.04),ncol=3,frameon=False,fontsize=8)
    b.legend(loc='upper left',bbox_to_anchor=(1.005,1),fontsize=8,frameon=False)
    for ax in [a,b]:axstyle(ax);ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    save(fig,out,'03_24h_forecast_and_absolute_errors')

def fig_peak(data,out,cap,warn):
    d=load(data,'short_term_test_predictions.csv')
    if d is None:return
    d['timestamp']=pd.to_datetime(d.timestamp)
    index=int(d.actual_kw.idxmax()); peak_time=d.iloc[index].timestamp
    w=d[(d.timestamp>=peak_time-pd.Timedelta(hours=12))&(d.timestamp<peak_time+pd.Timedelta(hours=12))]
    fig,ax=plt.subplots(figsize=(11.7,4.7),constrained_layout=True)
    ax.plot(w.timestamp,w.actual_kw,c='#161a20',lw=2.5,label='Observed')
    for name,(col,color,style) in MODEL_COLS.items():ax.plot(w.timestamp,w[col],color=color,linestyle=style,lw=1.5,label=name)
    ax.axhline(cap,c=BLUE,lw=1.1,ls=(0,(8,4)),label=f'Planning threshold ({cap:g} kW)')
    ax.axhline(warn,c=BLUE,alpha=.65,lw=1.1,ls=(0,(3,4)),label=f'Warning ({warn:g} kW)')
    ax.axvline(peak_time,c=GREY,ls=':',lw=1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %H:%M'))
    ax.set(title='Bexleyheath — Peak-demand detail within held-out test',xlabel='Historical test timestamp',ylabel='Demand (kW)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.04),ncol=4,frameon=False,fontsize=8)
    axstyle(ax);save(fig,out,'04_24h_peak_detail')

def fig_scatter(data,out):
    d=load(data,'short_term_test_predictions.csv')
    if d is None:return
    fig,ax=plt.subplots(figsize=(6.7,5.2),constrained_layout=True)
    ax.scatter(d.actual_kw,d.lstm_kw,s=8,c=BLUE,alpha=.25,rasterized=True)
    mx=max(d.actual_kw.max(),d.lstm_kw.max())
    ax.plot([0,mx],[0,mx],ls='--',color=RED,lw=1.2,label='Perfect agreement')
    ax.set(xlabel='Observed demand (kW)',ylabel='LSTM predicted demand (kW)',title='Bexleyheath — Held-out actual vs LSTM predictions')
    ax.legend(frameon=False);axstyle(ax);save(fig,out,'05_lstm_actual_vs_predicted_scatter')

def fig_residuals(data,out):
    d=load(data,'short_term_test_predictions.csv')
    if d is None:return
    residual=[(d.actual_kw-d[c]).dropna().values for c,_,_ in MODEL_COLS.values()]
    fig,ax=plt.subplots(figsize=(9.1,4.5),constrained_layout=True)
    bp=ax.boxplot(residual,labels=list(MODEL_COLS),showfliers=False,patch_artist=True,medianprops={'color':RED,'linewidth':1.5})
    for p,c in zip(bp['boxes'],[ORANGE,GREEN,PURPLE,BLUE]):p.set_facecolor(c);p.set_alpha(.22)
    ax.axhline(0,c=GREY,ls='--',lw=1)
    ax.set(title='Bexleyheath — Held-out residual distributions (outliers hidden)',ylabel='Actual − predicted (kW)')
    axstyle(ax);save(fig,out,'06_residual_boxplot')

def fig_confusions(data,out):
    d=load(data,'short_term_model_comparison.csv')
    if d is None:return
    names=list(MODEL_COLS); fig,axes=plt.subplots(2,2,figsize=(10.4,8.2),constrained_layout=True)
    cmap=ListedColormap(['#eef5fb','#b1cfe6','#2c68a8','#0f3767'])
    for ax,name in zip(axes.flat,names):
        row=d[d.Model==name]
        if row.empty:ax.axis('off');continue
        x=row.iloc[0]; matrix=np.array([[x.TN,x.FP],[x.FN,x.TP]],dtype=int)
        ax.imshow(np.log1p(matrix),cmap='Blues',vmin=0,vmax=np.log1p(matrix.max()))
        ax.set_xticks([0,1],['No breach','Breach']);ax.set_yticks([0,1],['No breach','Breach'])
        ax.set(xlabel='Predicted',ylabel='Actual',title=name)
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{matrix[i,j]:,}',ha='center',va='center',fontsize=12,fontweight='bold',color='white' if matrix[i,j]>matrix.max()*.4 else NAVY)
    fig.suptitle('Bexleyheath — Capacity-breach confusion matrices',fontweight='bold')
    save(fig,out,'07_four_model_confusion_matrices')

def fig_importance(data,out):
    files=[('Random Forest','random_forest_feature_importance.csv',BLUE),('XGBoost','xgboost_feature_importance.csv',PURPLE)]
    fig,axes=plt.subplots(1,2,figsize=(11,5.2),constrained_layout=True)
    created=False
    for ax,(name,path,color) in zip(axes,files):
        d=load(data,path)
        if d is None:ax.axis('off');continue
        d=d.sort_values('importance').tail(10)
        ax.barh(d.feature,d.importance,color=color,alpha=.9,height=.66)
        ax.set(xlabel='Relative feature importance',title=name)
        axstyle(ax);created=True
    if created: save(fig,out,'08_tree_model_feature_importance')
    else:plt.close(fig)

def fig_losses(data,out):
    d=load(data,'short_term_lstm_epoch_losses.csv'); e=load(data,'30day_bexleyheath_training_history.csv')
    if d is None and e is None:return
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,df,label in [(axes[0],d,'Short-term LSTM'),(axes[1],e,'Direct 30-day LSTM')]:
        if df is None:ax.axis('off');continue
        ax.plot(df.epoch,df.loss,marker='o',ms=3,c=BLUE,lw=1.4,label='Train')
        ax.plot(df.epoch,df.val_loss,marker='o',ms=3,c=ORANGE,lw=1.4,label='Validation')
        ix=df.val_loss.idxmin();ax.axvline(df.loc[ix,'epoch'],c=GREY,ls=':',lw=1)
        ax.set(title=label,xlabel='Epoch',ylabel='Normalised model loss');ax.legend(frameon=False);axstyle(ax)
    fig.suptitle('Bexleyheath — Training and validation behaviour',fontweight='bold')
    save(fig,out,'09_lstm_training_validation_loss')

def fig_winners(data,out):
    w=load(data,'short_term_nine_criteria_winners.csv')
    if w is None:return
    models=list(MODEL_COLS)
    m=np.zeros((len(w),len(models)))
    for i,n in enumerate(w.WinningModel):
        if n in models:m[i,models.index(n)]=1
    fig,ax=plt.subplots(figsize=(10.7,5.3),constrained_layout=True)
    ax.imshow(m,cmap=ListedColormap([LIGHT,BLUE]),vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(len(models)),models);ax.set_yticks(range(len(w)),w.Criterion)
    for i,j in zip(*np.where(m>0)):ax.text(j,i,'WIN',ha='center',va='center',c='white',fontweight='bold')
    ax.set(title='Bexleyheath — Nine-criterion model winner scorecard')
    ax.set_xticks(np.arange(-.5,len(models),1),minor=True);ax.set_yticks(np.arange(-.5,len(w),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',bottom=False,left=False)
    save(fig,out,'10_nine_criterion_winner_scorecard')

def fig_accuracy(data,out):
    d=load(data,'short_term_historical_accuracy_by_model.csv')
    days=load(data,'short_term_historical_accuracy_by_day.csv')
    if d is None or days is None:return
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.5),constrained_layout=True)
    ax=axes[0];vals=d.Within_Tolerance_Pct.to_numpy();y=np.arange(len(d))
    ax.hlines(y,0,vals,color='#bac8d7',lw=2);ax.scatter(vals,y,c=BLUE,s=80,zorder=3)
    for k,v in enumerate(vals):ax.text(v+1,k,f'{v:.1f}%',va='center',fontsize=9)
    ax.set_yticks(y,d.Model);ax.set_xlim(0,108);ax.invert_yaxis()
    ax.set(xlabel='Predictions within ±1 kW (%)',title='Held-out accuracy by model');axstyle(ax)
    ax=axes[1];days=days[days.model=='LSTM'].copy();days['date']=pd.to_datetime(days.date)
    ax.plot(days.date,days.within_tolerance_pct,c=BLUE,marker='o',ms=3,lw=1)
    ax.set(xlabel='Historical test date',ylabel='Within ±1 kW (%)',title='LSTM daily accuracy',ylim=(0,103))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'));ax.tick_params(axis='x',rotation=25);axstyle(ax)
    save(fig,out,'11_historical_accuracy_evidence')

def fig_30day(data,out):
    d=load(data,'30day_bexleyheath_heldout_forecast.csv')
    if d is None:return
    d.timestamp=pd.to_datetime(d.timestamp)
    fig,ax=plt.subplots(figsize=(12.4,4.8),constrained_layout=True)
    ax.plot(d.timestamp,d.actual_kw,c=BLUE,lw=.7,label='Observed')
    ax.plot(d.timestamp,d.lstm_kw,c=RED,lw=.8,label='Direct 30-day LSTM')
    ax.plot(d.timestamp,d.persistence_kw,c=GREEN,lw=.7,alpha=.65,label='30-day persistence')
    ax.set(title='Bexleyheath — Direct 30-day demand prediction',xlabel='Historical test date',ylabel='Demand (kW)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.03),ncol=3,frameon=False);axstyle(ax)
    save(fig,out,'12_direct_30day_demand_forecast')

def fig_depot_comparison(data,out):
    d=load(data,'30day_all_depots_test_metrics.csv')
    if d is None:return
    d=d.sort_values('LSTM_MAE_kW',ascending=True)
    y=np.arange(len(d));fig,ax=plt.subplots(figsize=(10.6,5.4),constrained_layout=True)
    for i,row in enumerate(d.itertuples()):ax.plot([row.LSTM_MAE_kW,row.Persistence_MAE_kW],[i,i],color='#b7c6d4',lw=2)
    ax.scatter(d.LSTM_MAE_kW,y,color=BLUE,s=65,label='LSTM',zorder=3)
    ax.scatter(d.Persistence_MAE_kW,y,color=ORANGE,s=65,marker='D',label='Persistence',zorder=3)
    ax.set_yticks(y,d.Depot);ax.invert_yaxis()
    ax.set(title='Direct 30-day model comparison across nine depots',xlabel='Held-out MAE (kW; lower is better)')
    ax.legend(frameon=False);axstyle(ax);save(fig,out,'13_30day_depot_mae_dumbbell')
    cols=['Depot','LSTM_MAE_kW','LSTM_RMSE_kW','Persistence_MAE_kW','Test_Windows','Training_Seconds']
    t=d[cols].copy().sort_values('Depot'); t['LSTM improvement (%)']=100*(t.Persistence_MAE_kW-t.LSTM_MAE_kW)/t.Persistence_MAE_kW
    caption_table(t.round(3),out.parent/'tables','13_30day_depot_results')

def fig_recursive(data,out):
    d=load(data,'24_hour_recursive_lstm_forecast.csv')
    if d is None:return
    d.timestamp=pd.to_datetime(d.timestamp)
    fig,ax=plt.subplots(figsize=(10.6,4),constrained_layout=True)
    ax.plot(d.timestamp,d.forecast_kw,c=RED,lw=1.8,label='Recursive 24-hour prediction')
    ax.set(title='Bexleyheath — Recursive 24-hour LSTM demand prediction',ylabel='Predicted demand (kW)',xlabel='Forecast timestamp')
    ax.legend(frameon=False);axstyle(ax);save(fig,out,'14_recursive_24h_lstm_forecast')

def generate_tables(data,out):
    comp=load(data,'short_term_model_comparison.csv')
    if comp is None:return
    columns=['Model','MAE_kW','RMSE_kW','R2','F1','BalancedAccuracy','Recall','FalseAlarmRatio','PeakDemandMAE_kW','TrainingSeconds']
    t=comp[columns].copy()
    for field in ['F1','BalancedAccuracy','Recall','FalseAlarmRatio']:t[field]=t[field]*100
    t=t.rename(columns={'MAE_kW':'MAE (kW)','RMSE_kW':'RMSE (kW)','R2':'R²','F1':'F1-score (%)','BalancedAccuracy':'Balanced accuracy (%)','Recall':'Breach recall (%)','FalseAlarmRatio':'False alarm ratio (%)','PeakDemandMAE_kW':'Peak-demand MAE (kW)','TrainingSeconds':'Training time (seconds)'})
    caption_table(t.round(3),out,'01_short_term_nine_criteria_results')
    raw=comp[['Model','TN','FP','FN','TP','ActualPeakIntervals','PredictedAlerts']].copy()
    caption_table(raw,out,'03_capacity_breach_confusion_counts')
    qual=load(data,'01_data_quality_all_nine_depots.csv')
    if qual is not None:caption_table(qual,out,'04_nine_depot_data_quality')
    acc=load(data,'short_term_historical_accuracy_by_model.csv')
    if acc is not None:caption_table(acc.round(3),out,'05_historical_accuracy_results')
    w=load(data,'short_term_nine_criteria_winners.csv')
    if w is not None:caption_table(w,out,'06_winner_by_criterion')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('.'),help='CSV folder (default: current folder)')
    ap.add_argument('--output',type=Path,default=Path('journal_report_output'))
    ap.add_argument('--capacity',type=float,default=17.,help='Bexleyheath planning threshold (kW), for DISPLAY ONLY')
    ap.add_argument('--warning-pct',type=float,default=80.)
    args=ap.parse_args()
    args.data=args.data.expanduser().resolve();args.output=args.output.expanduser().resolve()
    if not args.data.exists():ap.error(f'Input folder not found: {args.data}')
    if args.capacity<=0 or not 0<args.warning_pct<100:ap.error('Use positive capacity and warning percentage between 0 and 100.')
    figs=args.output/'figures';tables=args.output/'tables';figs.mkdir(parents=True,exist_ok=True);tables.mkdir(parents=True,exist_ok=True)
    print('Reading CSVs from:',args.data)
    print('Saving figures to:',figs)
    functions=[lambda:fig_historical(args.data,figs,args.capacity,args.capacity*args.warning_pct/100),
               lambda:fig_split(args.data,figs),lambda:fig_24h(args.data,figs),
               lambda:fig_peak(args.data,figs,args.capacity,args.capacity*args.warning_pct/100),
               lambda:fig_scatter(args.data,figs),lambda:fig_residuals(args.data,figs),
               lambda:fig_confusions(args.data,figs),lambda:fig_importance(args.data,figs),
               lambda:fig_losses(args.data,figs),lambda:fig_winners(args.data,figs),
               lambda:fig_accuracy(args.data,figs),lambda:fig_30day(args.data,figs),
               lambda:fig_depot_comparison(args.data,figs),lambda:fig_recursive(args.data,figs),
               lambda:generate_tables(args.data,tables)]
    failures=[]
    for function in functions:
        try:function()
        except Exception as exc:
            failures.append(str(exc));print('   ! Problem:',repr(exc))
    print(f'\nFinished: {len(list(figs.glob("*.png")))} plots and {len(list(tables.glob("*.csv")))} editable CSV tables.')
    if failures:print('Check messages above; missing inputs or mismatched CSV formats may affect individual plots.')
    print('Word: Insert → Pictures → This Device; choose PNG files from figures/.')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
