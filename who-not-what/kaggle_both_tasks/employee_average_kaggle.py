"""Kaggle counterpart of employee_average.py: Task B, behaviour only, employee-separated folds as in kag_taskA.py. Each unseen employee's 180 daily scores -> mean and highest day."""
import kag_taskA as K,numpy as np,pandas as pd
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as A,average_precision_score as P
def job(j):
    r,k,f=j; y=K.Y['B']; c=K.S['behav']; m=np.isin(K.e,K.E.index[list(StratifiedKFold(5,shuffle=True,random_state=42+r).split(K.E.index,K.E))[k][1]]); a=np.where(~m)[0]; t=np.where(m)[0]
    g=np.random.RandomState(r*10+k); p=a[y[a]==1]; n=g.choice(a[y[a]==0],len(p),replace=False); s=np.r_[p,n]; g.shuffle(s)
    mo=K.make(f,42).fit(K.X[s][:,c],y[s]); q=mo.predict(K.X[t][:,c]) if f in('NN','AE') else mo.predict_proba(K.X[t][:,c])[:,1]
    h=pd.DataFrame(dict(u=K.e[t],y=y[t],p=q)).groupby('u').agg(y=('y','first'),mean=('p','mean'),top=('p','max'))
    return 'kaggle',r,k,f,'behav',int(h.y.sum()),len(h),A(y[t],q),P(y[t],q),A(h.y,h['mean']),P(h.y,h['mean']),A(h.y,h.top),P(h.y,h.top)
if __name__=='__main__':
    with get_context('spawn').Pool(2) as Q: R=list(Q.imap_unordered(job,[(r,k,f) for f in('XGB','LR','RF','NN','AE') for r in range(3) for k in range(5)]))
    d=pd.DataFrame(R,columns='data rep fold model feats n_ins n_emp day_auc day_ap mean_auc mean_ap top_auc top_ap'.split()).sort_values(['model','rep','fold']); d.to_csv('emp_kaggle.csv',index=False); print(d.groupby('model')[['day_auc','mean_auc','mean_ap','top_auc','top_ap']].agg(['mean','min']).round(4).to_string())
    f=pd.read_csv('../results/kaggle_day_level/kag_folds.csv'); print(f.columns.tolist()); f.columns=['task','test','rep','fold','model','feats']+list(f.columns[6:]); m=d.merge(f[(f.task=='B')&(f.test=='disjoint')],on=['rep','fold','model','feats']); print(len(m),'max diff from saved',(m.day_auc-m.auc).abs().max())
