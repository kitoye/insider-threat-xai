"""Two checks asked for by a reviewer, Kaggle dataset.
thin: Task A, XGBoost. Keep at most K flagged days per malicious employee (K=all,45,26,13) and drop the other flagged days,
      either from training only ('train') or from training and test ('both'). Time split at day 120 and random/unseen folds. 3 draws x 5 employee folds.
Everything else as in kag_taskA.py."""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,pandas as pd
from multiprocessing import get_context
import kag_taskA as K
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
y=K.Y['A']; B=K.Y['B']; e=K.e; day=K.day
def job(j):
    prot,r,k,kp,mode,sub=j; g=np.random.RandomState(100*r+k); keep=np.ones(len(y),bool)
    if kp:
        i=np.where((y==1)&(B==1))[0]; i=i[g.permutation(len(i))]; n=pd.Series(e[i]).groupby(e[i]).cumcount().values; keep[i[n>=kp]]=False
    m=np.isin(e,K.E.index[list(StratifiedKFold(5,shuffle=True,random_state=42+r).split(K.E.index,K.E))[k][1]]); T=keep if mode=='both' else np.ones(len(y),bool)
    if prot=='time': a=np.where(~m&(day<120)&keep)[0]; te={'same':np.where(~m&(day>=120)&T)[0],'new':np.where(m&(day>=120)&T)[0]}
    else:
        ra,rb=list(StratifiedKFold(5,shuffle=True,random_state=42+r).split(e,y))[k]
        if prot=='random': a=ra[keep[ra]]; te={'random':rb[T[rb]]}
        else: a=np.where(~m&keep)[0]; te={'unseen':np.where(m&T)[0]}
    p=a[y[a]==1]; n=a[y[a]==0]; n=g.choice(n,5*len(p),replace=False); t=np.r_[p,n]; g.shuffle(t); c=K.S[sub]
    mo=K.make('XGB',42).fit(K.X[t][:,c],y[t]); o=[]
    for nm,t in te.items(): q=mo.predict_proba(K.X[t][:,c])[:,1]; o.append((prot,nm,r,k,kp or 999,mode,sub,int(y[t].sum()),len(t),roc_auc_score(y[t],q),average_precision_score(y[t],q)))
    return o
if __name__=='__main__':
    J=[(p,r,k,kp,md,s) for p in('time','random','unseen') for r in range(3) for k in range(5) for kp,md in((None,'both'),(45,'both'),(26,'both'),(13,'both'),(45,'train'),(26,'train'),(13,'train')) for s in('all','behav','fixed') if not(p!='time' and md=='train')]
    with get_context('spawn').Pool(2) as P: R=[x for o in P.imap_unordered(job,J,chunksize=4) for x in o]
    d=pd.DataFrame(R,columns='prot test rep fold kept mode feats npos n auc prauc'.split()); d.to_csv('review_kaggle_thin.csv',index=False)
    print(d.groupby(['mode','feats','kept','test'])[['auc','prauc']].mean().unstack().round(3).to_string())
