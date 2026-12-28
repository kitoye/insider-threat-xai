"""Kaggle dataset under the CERT design. Task A: day flag is_malicious. Task B: is_emp_malicious (label constant per employee).
random = 5 stratified folds over rows; disjoint = 5 folds over employees (stratified by malicious yes/no); 3 repeats, 1 model seed.
Training negatives undersampled: A 5 per positive, B 1 per positive (fixed before any result was seen). Every test uses all days at their natural rate.
time = train before day 90 or 120, test later days of the same and of unseen employees (LR, RF, XGB).
Intervals: 1,000 resamples of whole employees, malicious and others separately, repeat-0 folds pooled, same resamples for both protocols."""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,json,time,warnings; warnings.filterwarnings('ignore')
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
D=pd.read_pickle('d.pkl'); F=json.load(open('f.json')); X=D[F].astype('float32').values; e=D.employee_id.values
Y={'A':D.is_malicious.astype(int).values,'B':D.is_emp_malicious.astype(int).values}; E=pd.Series(Y['B'],index=e).groupby(level=0).first()
day=D.sort_values(['employee_id','date']).groupby('employee_id').cumcount().reindex(D.index).values
S={'all':list(range(37)),'fixed':list(range(6)),'behav':list(range(6,37))}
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
    task,prot,r,k,f,sub=j; y=Y[task]; c=S[sub]
    if prot=='random': a,b=list(StratifiedKFold(5,shuffle=True,random_state=42+r).split(e,y))[k]; te={'random':b}
    else:
        m=np.isin(e,E.index[list(StratifiedKFold(5,shuffle=True,random_state=42+r).split(E.index,E))[k][1]])
        if prot=='disjoint': a=np.where(~m)[0]; te={'disjoint':np.where(m)[0]}
        else: q=int(prot); a=np.where(~m&(day<q))[0]; te={f'{q} same':np.where(~m&(day>=q))[0],f'{q} new':np.where(m&(day>=q))[0]}
    g=np.random.RandomState(r*10+k); p=a[y[a]==1]; n=a[y[a]==0]; n=g.choice(n,min(len(n),len(p)*(5 if task=='A' else 1)),replace=False); t=np.r_[p,n]; g.shuffle(t)
    m=make(f,42).fit(X[t][:,c],y[t]); out=[]; keep=[]
    for nme,t in te.items():
        q=m.predict(X[t][:,c]) if f in('NN','AE') else m.predict_proba(X[t][:,c])[:,1]; o=np.argsort(-q,kind='stable')[:len(q)//100]
        out.append((task,nme,r,k,f,sub,int(y[t].sum()),len(t),roc_auc_score(y[t],q),average_precision_score(y[t],q),y[t][o].mean(),y[t][o].sum()/y[t].sum()))
        if r==0 and prot in('random','disjoint'): keep.append((nme,t,q.astype('float32')))
    return j,out,keep
def boot(K):
    ui=pd.factorize(e)[0]; nu=ui.max()+1; lab=E.loc[pd.factorize(e)[1]].values; I=np.where(lab==1)[0]; O=np.where(lab==0)[0]; g=np.random.RandomState(0)
    W=np.array([np.bincount(np.r_[g.choice(I,len(I)),g.choice(O,len(O))],minlength=nu) for _ in range(1000)],'float64'); W=np.vstack([np.ones(nu),W]); res={}
    for key,v in K.items():
        y=Y[key[0]]; st={}
        for n,p in v.items():
            o=np.argsort(-p,kind='stable'); yo=y[o]; uo=ui[o]; r=[]
            for w in W: q=w[uo]; tp=np.cumsum(q*yo); al=np.cumsum(q); fp=al-tp; r.append((np.sum(q*(1-yo)*tp)/(tp[-1]*fp[-1]),np.sum(q*yo*tp/np.maximum(al,1e-9))/tp[-1]))
            st[n]=np.array(r)
        d=st['random']-st['disjoint']; res['|'.join(key)]={n:[x.tolist() for x in np.c_[s[0],np.percentile(s[1:],[2.5,97.5],0).T]] for n,s in {**st,'diff':d}.items()}
    return res
if __name__=='__main__':
    J=[(t,p,r,k,f,s) for t in 'AB' for p in('random','disjoint') for r in range(3) for k in range(5) for f in('XGB','RF','LR','NN','AE') for s in S]
    J+=[(t,q,0,k,f,s) for t in 'AB' for q in('90','120') for k in range(5) for f in('XGB','RF','LR') for s in S]
    J.sort(key=lambda j:(j[4] in('NN','AE'),j[2])); R=[];K={};t0=time.time(); print(len(J),flush=True)
    with get_context('spawn').Pool(2,maxtasksperchild=30) as P:
        for i,(j,o,kp) in enumerate(P.imap_unordered(job,J)):
            R+=o
            for n,t,q in kp: K.setdefault((j[0],j[4],j[5]),{}).setdefault(n,np.zeros(len(e),'float32'))[t]=q
            if i%20==0 or i==len(J)-1: pd.DataFrame(R,columns='task test rep fold model feats npos n auc prauc prec1 rec1'.split()).to_csv('kag_folds.csv',index=False); print(i+1,round(time.time()-t0),flush=True)
    json.dump(boot(K),open('kag_boot.json','w')); print('ALLDONE',round(time.time()-t0),flush=True)
