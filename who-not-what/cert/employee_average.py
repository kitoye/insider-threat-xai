"""Employee-level check asked for in the second review. Usage: employee_average.py DAY.pkl TAG WORKERS
Task B models trained exactly as in cert_run.py (untuned, employee-separated folds, 3 seeds averaged). Each unseen employee's daily scores are
averaged over all of that employee's days, and employees (not days) are ranked. The highest single day is a second summary.
Writes emp_TAG.csv. day_auc must equal the saved cert_folds.csv value for the same fold: that is the control."""
import sys,os; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,pandas as pd
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as A,average_precision_score as P
DAY,TAG,NW=sys.argv[1:4]
D=pd.read_pickle(DAY).sort_values(['u','d']).reset_index(drop=True); PSY=['O','C','E','A','N']; ORG=['role','functional_unit','department','team','supervisor']
D[ORG]=D[ORG].astype(object).where(D[ORG].notna(),'none')
BEH=[x for x in D.columns if x not in ['u','d','scenario','mal','business_unit']+PSY+ORG]
u=D.u.values; y=(D.scenario>0).values.astype(int)
cod=pd.DataFrame({o:pd.factorize(D[o].astype(str),sort=True)[0] for o in ORG})
LOW=[o for o in ORG if TAG=='r4.2' or D[o].nunique()<=50]; HIGH=[o for o in ORG if o not in LOW]  # r4.2: every field one-hot, as in its original run
oh=pd.concat([pd.get_dummies(D[LOW].astype(str),dtype='float32'),cod[HIGH].astype('float32')],axis=1)
X={'tree':np.c_[D[BEH].values,D[PSY].values,cod.values].astype('float32'),'dense':np.c_[D[BEH].values,D[PSY].values,oh.values].astype('float32')}
nb=len(BEH); COL={k:{'behav':list(range(nb)),'fixed':list(range(nb,X[k].shape[1])),'all':list(range(X[k].shape[1]))} for k in X}
US=D.groupby('u').scenario.first()
UF=[[US.index[t] for _,t in StratifiedKFold(5,shuffle=True,random_state=42+r).split(US.index,US)] for r in range(3)]
def sample(i,s):
    r=np.random.RandomState(s); p=i[y[i]==1]; n=i[y[i]==0]; n=r.choice(n,min(len(n),len(p)),replace=False); o=np.r_[p,n]; r.shuffle(o); return o
def make(f,s):
    if f=='XGB':
        from xgboost import XGBClassifier
        return XGBClassifier(eval_metric='logloss',n_estimators=300,max_depth=7,learning_rate=.2,subsample=.8,random_state=s,n_jobs=1)
    if f=='RF':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200,min_samples_split=5,random_state=s,n_jobs=1)
    if f=='LR':
        from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    from nets import Net
    return Net(d=16 if f=='AE' else None,seed=s)
def job(j):
    r,k,f,s=j; m=np.isin(u,UF[r][k]); a=np.where(~m)[0]; b=np.where(m)[0]; kd='tree' if f in('XGB','RF') else 'dense'; c=COL[kd][s]; Q=[]
    for z in range(3):
        t=sample(a,r*10+z); mo=make(f,42+z).fit(X[kd][np.ix_(t,c)],y[t]); Z=X[kd][np.ix_(b,c)]; Q.append((mo.predict(Z) if f in('NN','AE') else mo.predict_proba(Z)[:,1]).astype('float32'))
    p=np.mean(Q,0); g=pd.DataFrame(dict(u=u[b],y=y[b],p=p)).groupby('u').agg(y=('y','first'),mean=('p','mean'),top=('p','max'),days=('p','size'))
    return TAG,r,k,f,s,int(g.y.sum()),len(g),A(y[b],p),P(y[b],p),A(g.y,g['mean']),P(g.y,g['mean']),A(g.y,g.top),P(g.y,g.top),A(g.y,-g.days)
if __name__=='__main__':
    print(TAG,len(D),y.sum(),len(US),nb,'coded',HIGH,flush=True)
    J=[(r,k,f,s) for f in('XGB','LR','RF','NN','AE') for s in('behav','all','fixed') for r in range(3) for k in range(5)]; R=[]
    with get_context('spawn').Pool(int(NW)) as Q:
        for x in Q.imap_unordered(job,J): R.append(x); print(len(R),x,flush=True) if len(R)%15==0 else None
    d=pd.DataFrame(R,columns='data rep fold model feats n_ins n_emp day_auc day_ap mean_auc mean_ap top_auc top_ap fewdays_auc'.split()).sort_values(['model','feats','rep','fold']); d.to_csv(f'emp_{TAG}.csv',index=False)
    print(d.groupby(['model','feats'])[['day_auc','mean_auc','mean_ap','top_auc','top_ap','fewdays_auc']].mean().round(4).to_string()); print('EMPDONE',TAG,flush=True)
