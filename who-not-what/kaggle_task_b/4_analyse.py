import pickle,numpy as np,pandas as pd,sys,json,os
from collections import defaultdict
from scipy.stats import t as Tt
from sklearn.metrics import roc_auc_score,average_precision_score,recall_score,precision_score,f1_score
W='work/'; b=pd.read_pickle(W+'bal.pkl'); D=pd.read_pickle(W+'full.pkl'); y=b.is_emp_malicious.values; yF=D.is_emp_malicious.values; eF=D.employee_id.values
R=[]
for f in('fixed','tuned'):
    if os.path.exists(W+f+'.pkl'): R+=pickle.load(open(W+f+'.pkl','rb'))
rows=[];emp=defaultdict(list)
for r in R:
    prot,n,fam,c,sub,rep,k,s=r['job']; yt=y[r['te']]; h=r['p']>=.5
    d=dict(prot=prot,model=n,sub=sub,rep=rep,fold=k,seed=s,auc=roc_auc_score(yt,r['p']),recall=recall_score(yt,h),precision=precision_score(yt,h,zero_division=0),f1=f1_score(yt,h),cfg=json.dumps(c))
    if 'pf' in r:
        q=yF[r['fi']]; d.update(auc_all=roc_auc_score(q,r['pf']),prauc_all=average_precision_score(q,r['pf']),prec_all=precision_score(q,r['pf']>=.5,zero_division=0),rec_all=recall_score(q,r['pf']>=.5))
        e=pd.DataFrame(dict(e=eF[r['fi']],p=r['pf'],y=q)).groupby('e').agg(p=('p','mean'),y=('y','first')); d.update(auc_emp=roc_auc_score(e.y,e.p),prauc_emp=average_precision_score(e.y,e.p)); emp[(n,sub,rep,s)].append(e)
    rows.append(d)
df=pd.DataFrame(rows); df.to_csv(W+'per_fold.csv',index=False)
pd.set_option('display.width',220); pd.set_option('display.max_columns',30); pd.set_option('display.max_rows',200)
M=[m for m in df.columns if m not in('prot','model','sub','rep','fold','seed','cfg')]
f=df.groupby(['prot','sub','model','rep','fold'])[M].mean(); s=f.groupby(['prot','sub','model']); mean=s.mean(); sd=s.std()
print(mean.round(4).to_string()); print('SD'); print(sd[['auc','recall','prauc_all','auc_emp']].round(4).to_string()); mean.to_csv(W+'summary_mean.csv'); sd.to_csv(W+'summary_sd.csv')
def ct(a,c,m,sa='all',sc='all'):
    d=(f.loc[('grouped',sa,a),m]-f.loc[('grouped',sc,c),m]); n=len(d); t=d.mean()/np.sqrt((1/n+1/4)*d.var(ddof=1)); return d.mean(),(d>0).sum(),n,2*Tt.sf(abs(t),n-1)
have=set(df[df.prot=='grouped'].model)
P=[('AE d=16','No AE'),('AE d=8','No AE'),('AE d=24','No AE'),('AE d=32','No AE'),('AE d=16','XGB'),('AE d=16','RF'),('AE d=16','MLP'),('AE d=16','LR'),('RF','XGB'),('tuned AE','tuned NN'),('tuned AE','tuned XGB'),('tuned AE','tuned RF'),('tuned AE','tuned LR'),('tuned XGB','XGB'),('tuned RF','RF'),('tuned NN','No AE'),('tuned AE','AE d=16'),('tuned XGB','tuned LR'),('tuned RF','tuned XGB'),('tuned RF','tuned LR'),('tuned NN','tuned LR')]
print('corrected resampled t'); out=[]
for a,c in P:
    if a in have and c in have:
        for m in('auc','recall','prauc_all','auc_emp'):
            r=ct(a,c,m); out.append((a,c,m,*r)); print(f'{a:10s} - {c:10s} {m:9s} diff {r[0]:+.4f} wins {r[1]}/{r[2]} p={r[3]:.3f}')
pd.DataFrame(out,columns='a b metric diff wins n p'.split()).to_csv(W+'tests.csv',index=False)
# employee bootstrap of per-fold day-level AUC on OOF is costly; use employee-level OOF scores (rep 0, seed 0)
rng=np.random.RandomState(0); E={n:pd.concat(emp[(n,'all',0,0)]).sort_index() for n in have if (n,'all',0,0) in emp}
if E:
    Y=next(iter(E.values())).y.values; po=np.where(Y==1)[0]; ne=np.where(Y==0)[0]; I=[np.r_[rng.choice(po,len(po)),rng.choice(ne,len(ne))] for _ in range(1000)]
    for n,e in sorted(E.items()):
        a=[roc_auc_score(Y[i],e.p.values[i]) for i in I]; print('employee AUC pooled',n,round(roc_auc_score(Y,e.p),4),np.percentile(a,[2.5,97.5]).round(3))
print(df[df.model.str.startswith('tuned')&(df.seed==0)].groupby('model').cfg.value_counts().to_string())
