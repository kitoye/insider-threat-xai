"""Fixed-attribute leakage on CERT (r4.2 protocol, reused for r5.2 and r6.2). Usage: cert_run.py DAY.pkl OUTDIR WORKERS [quick]
Task A: is this user-day malicious (answer key)?  Task B: does this user-day belong to an insider (label constant per employee, as in the Kaggle data)?
random = record-level folds; disjoint = employee-separated folds; time = train before a date, test after it on the same and on unseen employees.
Training negatives are undersampled (A: 50 per positive, B: 1 per positive). Every test uses all days at their natural rate.
Changes from the r4.2 run, needed for the larger releases:
- organisational fields with more than 50 levels (supervisor, team in r6.2) are given as integer codes to the dense models instead of one-hot columns;
- employee folds are stratified by scenario only when every scenario has at least 5 insiders, otherwise by insider yes/no (r6.2 has one insider per scenario);
- with fewer than 10 insiders (r6.2) the tuned time split is skipped: training folds can hold no malicious day; duplicate cut dates are merged;
- time-split cut dates are the months by which 40% and 60% of malicious days have occurred (r4.2 used 2010-09-01 and 2010-11-01)."""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,time,json,warnings; warnings.filterwarnings('ignore')
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
DAY,OUT,NW=sys.argv[1],sys.argv[2],int(sys.argv[3]); Q=len(sys.argv)>4; os.makedirs(OUT,exist_ok=True)
D=pd.read_pickle(DAY).sort_values(['u','d']).reset_index(drop=True); PSY=['O','C','E','A','N']; ORG=['role','functional_unit','department','team','supervisor']
D[ORG]=D[ORG].astype(object).where(D[ORG].notna(),'none')
BEH=[x for x in D.columns if x not in ['u','d','scenario','mal','business_unit']+PSY+ORG]
u=D.u.values; Y={'A':D.mal.values.astype(int),'B':(D.scenario>0).values.astype(int)}
cod=pd.DataFrame({o:pd.factorize(D[o].astype(str),sort=True)[0] for o in ORG})
LOW=[o for o in ORG if D[o].nunique()<=50]; HIGH=[o for o in ORG if o not in LOW]
oh=pd.concat([pd.get_dummies(D[LOW].astype(str),dtype='float32'),cod[HIGH].astype('float32')],axis=1)
X={'tree':np.c_[D[BEH].values,D[PSY].values,cod.values].astype('float32'),'dense':np.c_[D[BEH].values,D[PSY].values,oh.values].astype('float32')}
del oh,cod; D=D[['u','d','scenario','mal']+PSY+ORG].copy()  # keep worker memory low on r6.2
nb=len(BEH); COL={k:{'behav':list(range(nb)),'psych':list(range(nb,nb+5)),'org':list(range(nb+5,X[k].shape[1])),'fixed':list(range(nb,X[k].shape[1])),'all':list(range(X[k].shape[1]))} for k in X}
US=D.groupby('u').scenario.first(); vc=US[US>0].value_counts(); STRAT=US if vc.min()>=5 else (US>0).astype(int)
def ufolds(rep): return [US.index[t] for _,t in StratifiedKFold(5,shuffle=True,random_state=42+rep).split(US.index,STRAT)]
UF=[ufolds(r) for r in range(3)]
md=D.d[D.mal==1].sort_values(); CUTS=sorted({str(md.quantile(q).to_period('M').to_timestamp().date()) for q in ((.5,) if Q else (.4,.6))}); FEW=int((US>0).sum())<10
def sample(i,y,task,s):
    r=np.random.RandomState(s); p=i[y[i]==1]; n=i[y[i]==0]; n=r.choice(n,min(len(n),len(p)*(50 if task=='A' else 1)),replace=False); o=np.r_[p,n]; r.shuffle(o); return o
def make(f,c,s):
    if f=='XGB':
        from xgboost import XGBClassifier
        return XGBClassifier(**{**dict(eval_metric='logloss',n_estimators=300,max_depth=7,learning_rate=.2,subsample=.8),**c},random_state=s,n_jobs=1)
    if f=='RF':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**{**dict(n_estimators=200,min_samples_split=5),**c},random_state=s,n_jobs=1)
    if f=='LR':
        from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),LogisticRegression(**{**dict(max_iter=1000),**c}))
    from nets import Net
    return Net(**{**dict(d=16 if f=='AE' else None),**c},seed=s)
kind=lambda f:'tree' if f in('XGB','RF') else 'dense'
def pred(m,Z): return m.predict(Z) if type(m).__name__=='Net' else m.predict_proba(Z)[:,1]
def fp(f,c,s,tr,te,y,sub):
    k=kind(f); co=COL[k][sub]; m=make(f,c,s).fit(X[k][np.ix_(tr,co)],y[tr]); return [pred(m,X[k][np.ix_(t,co)]).astype('float32') for t in te]
def cands(f):
    r=np.random.RandomState(7); ch=lambda *a:a[r.randint(len(a))]
    if f=='LR': return [dict(C=v) for v in(1.,1e-4,1e-3,1e-2,1e-1)]
    L=[{}]
    for _ in range(9):
        L.append(dict(n_estimators=ch(50,100,200,400),max_depth=ch(1,2,3,4,6),learning_rate=ch(.02,.05,.1,.2),min_child_weight=ch(1,10,50),subsample=ch(.5,.8,1.),colsample_bytree=ch(.3,.6,1.),reg_lambda=ch(1,10,100)) if f=='XGB' else dict(max_depth=ch(5,8,12,None),min_samples_leaf=ch(1,10,50),max_features=ch('sqrt',.3,.6),max_samples=ch(None,.3)))
    return L[:3] if Q else L
def met(y,p):
    o=np.argsort(-p,kind='stable')[:max(1,len(p)//100)]
    return (roc_auc_score(y,p),average_precision_score(y,p),y[o].mean(),y[o].sum()/y.sum())
def tune(f,task,tr,y,sub,mode,s):
    C=cands(f); S=np.zeros((len(C),3))
    if mode=='random': V=[(tr[a],tr[b]) for a,b in StratifiedKFold(3,shuffle=True,random_state=s).split(tr,y[tr])]
    else:
        G=US[np.unique(u[tr])]; GS=(G>0).astype(int); V=[(tr[np.isin(u[tr],G.index[a])],tr[np.isin(u[tr],G.index[b])]) for a,b in StratifiedKFold(3,shuffle=True,random_state=s).split(G.index,GS)]
    for z,(a,b) in enumerate(V):
        a=sample(a,y,task,s)
        if y[a].sum()==0 or y[b].sum()==0 or y[b].sum()==len(b): S[:,z]=np.nan; continue
        for i,c in enumerate(C): S[i,z]=roc_auc_score(y[b],fp(f,{**c,**({'n_estimators':100} if f=='RF' else {})},s,a,[b],y,sub)[0])
    return C[int(np.nanmean(S,1).argmax())]
def job(j):
    task,prot,rep,k,f,sub,tun=j; y=Y[task]; t0=time.time()
    if prot=='random': a,b=list(StratifiedKFold(5,shuffle=True,random_state=42+rep).split(u,y))[k]; te={'random':b}
    elif prot=='disjoint': m=np.isin(u,UF[rep][k]); a=np.where(~m)[0]; te={'disjoint':np.where(m)[0]}
    else:
        m=np.isin(u,UF[0][k]); b4=(D.d<pd.Timestamp(prot)).values; a=np.where(~m&b4)[0]; te={prot+' same':np.where(~m&~b4)[0],prot+' new':np.where(m&~b4)[0]}
    te={n:t for n,t in te.items() if 0<y[t].sum()<len(t)}
    if not te or y[a].sum()==0: return [],[],time.time()-t0
    c=tune(f,task,a,y,sub,'random' if prot=='random' else 'group',7+rep) if tun else {}
    P=[np.mean(z,0) for z in zip(*[fp(f,c,42+s,sample(a,y,task,rep*10+s),list(te.values()),y,sub) for s in range(1 if Q else 3)])]
    rows=[(task,n,rep,k,f,sub,tun,json.dumps(c),int(y[t].sum()),len(t),*met(y[t],p)) for (n,t),p in zip(te.items(),P)]
    keep=[(j,n,t.astype('int32'),p) for (n,t),p in zip(te.items(),P)] if rep==0 and prot in('random','disjoint') else []
    return rows,keep,time.time()-t0
def safe(j):
    try: return job(j)
    except Exception as e: print('JOBFAIL',j,repr(e)[:200],flush=True); return [],[],0.
def jobs():
    J=[]; reps=range(1 if Q else 3); F=('LR','XGB','RF','NN','AE')
    for task in 'BA':
        for prot in('random','disjoint'):
            J+=[(task,prot,r,k,f,s,0) for r in reps for k in range(5) for f in F for s in('all','behav','fixed')]
            J+=[(task,prot,r,k,f,s,0) for r in reps for k in range(5) for f in('XGB','LR') for s in('psych','org')]
            J+=[(task,prot,r,k,f,s,1) for r in reps for k in range(5) for f in('XGB','RF','LR') if r<(1 if f=='RF' else 2) for s in('all','behav')]
        J+=[(task,cut,0,k,f,s,t) for cut in CUTS for k in range(5) for f,t in(('LR',0),('XGB',0),('RF',0),('NN',0),('XGB',1)) if not(t and FEW) for s in('all','behav','fixed')]
    return sorted(J,key=lambda j:(j[2],j[6],j[1] not in('random','disjoint'),j[0]))
def boot(K):
    """users resampled; same user-days scored under both protocols -> paired difference (random minus disjoint)"""
    ui=pd.factorize(u)[0]; nu=ui.max()+1; ins=np.where((US.loc[pd.factorize(u)[1]]>0).values)[0]; oth=np.setdiff1d(np.arange(nu),ins); B=50 if Q else 1000; rng=np.random.RandomState(0); W=np.zeros((B,nu),'float32')
    for b in range(B): W[b]=np.bincount(np.r_[rng.choice(ins,len(ins)),rng.choice(oth,len(oth))],minlength=nu)
    def stat(y,p):
        o=np.argsort(-p,kind='stable'); yo=y[o]; uo=ui[o]; r=[]
        for w in np.vstack([np.ones((1,nu),'float32'),W]):
            q=w[uo].astype('float64'); tp=np.cumsum(q*yo); al=np.cumsum(q); fpv=al-tp; r.append((np.sum(q*(1-yo)*tp)/(tp[-1]*fpv[-1]),np.sum(q*yo*tp/np.maximum(al,1e-9))/tp[-1]))
        return np.array(r)
    res={}
    for key,v in K.items():
        if set(v)>={'random','disjoint'}: s={n:stat(Y[key[0]],v[n]) for n in v}; d=s['random']-s['disjoint']; res['|'.join(map(str,key))]={n:[x.tolist() for x in np.c_[s[n][0],np.percentile(s[n][1:],[2.5,97.5],0).T]] for n in s}|{'diff':[x.tolist() for x in np.c_[d[0],np.percentile(d[1:],[2.5,97.5],0).T]]}
    return res
if __name__=='__main__':
    n1=lambda c:int((D.drop_duplicates('u')[c].astype(str).agg('|'.join,axis=1).value_counts()==1).sum())
    info=dict(rows=len(D),users=int(D.u.nunique()),pos={t:int(Y[t].sum()) for t in Y},insiders={str(k):int(v) for k,v in vc.items()},n_behav=nb,behav=BEH,
              onehot=LOW,coded=HIGH,dense_cols=int(X['dense'].shape[1]),strat='scenario' if STRAT is US else 'insider',cuts=CUTS,dates=[str(D.d.min().date()),str(D.d.max().date())],
              users_unique_profile={'psych':n1(PSY),'org':n1(ORG),'fixed':n1(PSY+ORG)}); print(json.dumps(info),flush=True)
    J=jobs(); R=[]; K={}; t0=time.time(); print('jobs',len(J),flush=True)
    with get_context('spawn').Pool(NW,maxtasksperchild=25) as P:
        for i,(r,kp,dt) in enumerate(P.imap_unordered(safe,J)):
            R+=r
            for j,n,t,p in kp: K.setdefault((j[0],j[4],j[5],j[6]),{}).setdefault(n,np.zeros(len(u),'float32'))[t]=p
            if i%20==0 or i==len(J)-1:
                pd.DataFrame(R,columns='task test rep fold model feats tuned cfg npos n auc prauc prec1 rec1'.split()).to_csv(OUT+'/cert_folds.csv',index=False); print(i+1,len(J),round(time.time()-t0),flush=True)
    json.dump(dict(info=info,boot=boot(K)),open(OUT+'/cert_boot.json','w')); print('ALLDONE',round(time.time()-t0),flush=True)
