"""Time-split test, strict version. 3 cut-offs x 5 employee folds x 3 seeds. Hyperparameters chosen inside the training data in two ways:
 val=time   : fit on earlier training days, validate on the last 30 training days of the SAME employees (common practice)
 val=group  : 3-fold employee-disjoint validation inside the training employees
Test at the natural positive rate on later days of (a) training employees, (b) employees never seen."""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd,time,json,warnings;warnings.filterwarnings('ignore')
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
from run import make,pr,cands
D=pd.read_pickle('work/full.pkl'); F=list(D.columns[3:]); X=D[F].astype(float).values; y=D.is_emp_malicious.values; e=D.employee_id.values
day=D.groupby('employee_id').cumcount().values; E=pd.Series(y,index=e).groupby(level=0).first()
S={'all':list(range(37)),'fixed6':list(range(6)),'behav31':list(range(6,37))}
def bal(i,s):
    r=np.random.RandomState(s); p=i[y[i]==1]; n=r.choice(i[y[i]==0],len(p),replace=False); o=np.r_[p,n]; r.shuffle(o); return o
def job(j):
    cut,k,fam,sub=j; c=S[sub]; a,b=list(StratifiedKFold(5,shuffle=True,random_state=42).split(E.index,E))[k]
    inT=np.isin(e,E.index[a]); tr=np.where(inT&(day<cut))[0]; te={'same employees':np.where(inT&(day>=cut))[0],'new employees':np.where(~inT&(day>=cut))[0]}
    C=cands(fam); f=lambda cfg:{**cfg,**({'n_estimators':100} if fam=='RF' else {})}
    ft=bal(tr[day[tr]<cut-30],k); vt=tr[day[tr]>=cut-30]
    st=[roc_auc_score(y[vt],pr(make(fam,f(q),42).fit(X[ft][:,c],y[ft]),X[vt][:,c])) for q in C]
    G=E.iloc[a]; sg=np.zeros((len(C),3))
    for z,(u,v) in enumerate(StratifiedKFold(3,shuffle=True,random_state=7).split(G.index,G)):
        fu=bal(tr[np.isin(e[tr],G.index[u])],k); vu=tr[np.isin(e[tr],G.index[v])]
        for i,q in enumerate(C): sg[i,z]=roc_auc_score(y[vu],pr(make(fam,f(q),42).fit(X[fu][:,c],y[fu]),X[vu][:,c]))
    out=[]; full=bal(tr,k)
    for how,i in (('published',0),('val=time',int(np.argmax(st))),('val=group',int(sg.mean(1).argmax()))):
        for s in range(1 if fam=='LR' else 3):
            m=make(fam,C[i],42+s).fit(X[full][:,c],y[full])
            for n,t in te.items():
                p=pr(m,X[t][:,c]); o=np.argsort(-p,kind='stable')[:len(p)//100]
                out.append((cut,k,fam,sub,how,i,s,n,roc_auc_score(y[t],p),average_precision_score(y[t],p),y[t][o].mean(),y[t][o].sum()/y[t].sum()))
    return out
if __name__=='__main__':
    J=[(c,k,f,'all') for c in(120,90,150) for k in range(5) for f in('LR','XGB','NN','AE','RF')]+[(120,k,f,s) for k in range(5) for f in('LR','XGB','RF') for s in('fixed6','behav31')]
    R=[];t=time.time()
    with get_context('spawn').Pool(2,maxtasksperchild=8) as P:
        for i,r in enumerate(P.imap_unordered(job,J)):
            R+=r; print(i+1,len(J),round(time.time()-t),flush=True)
            pd.DataFrame(R,columns='cut fold fam feats tuning cfg seed test auc prauc prec1 rec1'.split()).to_csv('work/ts2.csv',index=False)
    print('DONE')
