import numpy as np

def metrics(a,p,capacity,training_seconds=None):
    a,p=np.asarray(a,float),np.asarray(p,float)
    if a.shape!=p.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(p).all(): raise ValueError('Invalid paired predictions')
    e=a-p; b=a>=capacity; q=p>=capacity
    tp=int((b&q).sum()); fp=int((~b&q).sum()); fn=int((b&~q).sum()); tn=int((~b&~q).sum())
    div=lambda x,y: x/y if y else None
    recall=div(tp,tp+fn); spec=div(tn,tn+fp)
    return dict(MAE_kW=float(abs(e).mean()),RMSE_kW=float(np.sqrt((e**2).mean())),R2= None if np.var(a)==0 else float(1-(e**2).sum()/((a-a.mean())**2).sum()),Breach_Recall=recall,False_Alarm_Ratio=div(fp,tp+fp),F1=div(2*tp,2*tp+fp+fn),Balanced_Accuracy=None if recall is None or spec is None else (recall+spec)/2,PeakDemandMAE_kW=float(abs(e[b]).mean()) if b.any() else None,Training_Time_Seconds=training_seconds,TP=tp,FP=fp,FN=fn,TN=tn,Observations=a.size)
