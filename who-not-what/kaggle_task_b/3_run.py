"""Corrected rerun. Outer: StratifiedGroupKFold(5) by TRUE employee_id, repeated with split seeds 42,43,44 (15 test folds).
phase fixed: published hyperparameters, 3 model seeds; record-level comparison; feature subsets.
phase tuned: nested tuning, inner StratifiedGroupKFold(3), 12 candidates per family (first = published setting), chosen by ROC-AUC.
Every grouped model is scored on (a) the balanced test rows and (b) ALL days of the test employees (4.98% positive)."""
import sys,os; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,pickle,time,json,warnings; warnings.filterwarnings('ignore')
from multiprocessing import get_context
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
from sklearn.metrics import roc_auc_score
W='work/'; b=pd.read_pickle(W+'bal.pkl'); D=pd.read_pickle(W+'full.pkl'); T='is_emp_malicious'; F=list(b.columns[4:-1])
X=b[F].astype(float).values; y=b[T].values; g=b.employee_id.values; XF=D[F].astype(float).values; gF=D.employee_id.values
ST=F[:6]; assert ST[0]=='employee_seniority_years' and ST[-1]=='has_medical_history'
SUB={'all':list(range(37)),'static':list(range(6)),'behav':list(range(6,37))}
def make(fam,c,seed):
    from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
    if fam=='XGB':
        from xgboost import XGBClassifier
        return XGBClassifier(**{**dict(objective='binary:logistic',eval_metric='logloss',n_estimators=300,max_depth=7,learning_rate=.2,subsample=.8,colsample_bytree=1.,gamma=0),**c},random_state=seed,n_jobs=1)
    if fam=='RF':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**{**dict(n_estimators=200,min_samples_split=5,max_features='sqrt'),**c},random_state=seed,n_jobs=1)
    if fam=='LR':
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(),LogisticRegression(**{**dict(max_iter=2000),**c}))
    if fam=='MLP':
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(StandardScaler(),MLPClassifier((128,),alpha=1e-4,max_iter=500,random_state=seed))
    from nets import Net
    return Net(**c,seed=seed)
def pr(m,Z): return m.predict(Z) if type(m).__name__=='Net' else m.predict_proba(Z)[:,1]
def outer(rep): return list(StratifiedGroupKFold(5,shuffle=True,random_state=42+rep).split(X,y,g))
def rec(rep): return list(StratifiedKFold(5,shuffle=True,random_state=42+rep).split(X,y))
def fixed(j):
    prot,name,fam,c,sub,rep,k,s=j; co=SUB[sub]; tr,te=(outer if prot=='grouped' else rec)(rep)[k]
    m=make(fam,c,42+s).fit(X[tr][:,co],y[tr]); out=dict(job=j,te=te,p=pr(m,X[te][:,co]).astype('float32'))
    if prot=='grouped':
        assert not set(g[tr])&set(g[te]); fi=np.where(np.isin(gF,g[te]))[0]; out.update(fi=fi,pf=pr(m,XF[fi][:,co]).astype('float32'))
    return out
def cands(fam):
    r=np.random.RandomState(7); ch=lambda *a:a[r.randint(len(a))]; L=[]
    for _ in range(11):
        if fam=='XGB': L.append(dict(n_estimators=ch(50,100,200,400),max_depth=ch(1,2,3,4,6),learning_rate=ch(.02,.05,.1,.2),min_child_weight=ch(1,10,50,200),subsample=ch(.5,.8,1.),colsample_bytree=ch(.3,.6,1.),reg_lambda=ch(1,10,100)))
        elif fam=='RF': L.append(dict(max_depth=ch(3,5,8,12,None),min_samples_leaf=ch(1,10,50,200),max_features=ch('sqrt',.15,.3,.6),max_samples=ch(None,.3,.1)))
        elif fam=='LR': pass
        else:
            q=dict(hidden=ch((32,16),(64,32),(16,),(128,)),lr=ch(3e-4,1e-3),l2=ch(0.,1e-4,1e-3,5e-3),drop=ch(0.,.2,.5),epochs=ch(10,25,50),bs=ch(32,128)); L.append(q if fam=='NN' else dict(d=ch(4,8,16,24,32),**q))
    if fam=='LR': return [dict(C=v) for v in (1.,1e-5,1e-4,1e-3,3e-3,1e-2,1e-1,10.)]
    if fam=='NN': L=[dict(d=None,**q) for q in L]
    return [{'NN':dict(d=None),'AE':dict(d=16)}.get(fam,{})]+L
def tuned(j):
    fam,rep,k=j; tr,te=outer(rep)[k]; C=cands(fam); S=np.zeros((len(C),3))
    for f,(a,v) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=1000+rep).split(X[tr],y[tr],g[tr])):
        for i,c in enumerate(C): S[i,f]=roc_auc_score(y[tr][v],pr(make(fam,{**c,**({'n_estimators':100} if fam=='RF' else {})},42).fit(X[tr][a],y[tr][a]),X[tr][v]))
    c=C[S.mean(1).argmax()]; o=[]
    for s in range(1 if fam=='LR' else 3):
        r=fixed(('grouped','tuned '+fam,fam,c,'all',rep,k,s)); r['inner']=S.mean(1); o.append(r)
    return o
NN={'AE d=8':dict(d=8),'AE d=16':dict(d=16),'AE d=24':dict(d=24),'AE d=32':dict(d=32),'No AE':dict(d=None)}
if __name__=='__main__':
    ph=sys.argv[1]; J=[]
    if ph=='fixed':
        A=[('RF','RF',{}),('XGB','XGB',{}),('MLP','MLP',{})]+[(n,'NET',c) for n,c in NN.items()]
        for rep in range(3):
            for k in range(5):
                for n,f,c in A:
                    J+=[('grouped',n,f,c,'all',rep,k,s) for s in range(3)]+[('record',n,f,c,'all',rep,k,0)]
                    if n in('RF','XGB','AE d=16','No AE'): J+=[(p,n,f,c,u,rep,k,0) for p in('grouped','record') for u in('static','behav')]
                J+=[(p,'LR','LR',{},u,rep,k,0) for p in('grouped','record') for u in SUB]
        fn=fixed
    else: J=[(f,r,k) for r in range(3) for k in range(5) for f in('LR','XGB','NN','AE','RF')]; fn=tuned
    J=J[:int(sys.argv[2])] if len(sys.argv)>2 else J
    t=time.time(); R=[]
    with get_context('spawn').Pool(2,maxtasksperchild=60) as P:
        for i,r in enumerate(P.imap_unordered(fn,J)):
            R+=r if isinstance(r,list) else [r]
            if i%10==0 or ph=='tuned': print(i+1,len(J),round(time.time()-t),flush=True)
            if i%60==59: pickle.dump(R,open(W+ph+'.pkl','wb'))
    pickle.dump(R,open(W+ph+'.pkl','wb')); print('DONE',round(time.time()-t))
