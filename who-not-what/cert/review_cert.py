"""Usage: review_cert.py DAY.pkl TAG CUT ENC(0/1)"""
import os,sys; ENC=int(sys.argv[4])
if ENC: os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,pandas as pd
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
D=pd.read_pickle(sys.argv[1]).sort_values(['u','d']).reset_index(drop=True); TAG=sys.argv[2]; PSY=['O','C','E','A','N']; ORG=['role','functional_unit','department','team','supervisor']
D[ORG]=D[ORG].astype(object).where(D[ORG].notna(),'none')
BEH=[x for x in D.columns if x not in ['u','d','scenario','mal','business_unit']+PSY+ORG]
u=D.u.values; y=D.mal.values.astype(int); yB=(D.scenario>0).values.astype(int); US=D.groupby('u').scenario.first()
UF=[[US.index[t] for _,t in StratifiedKFold(5,shuffle=True,random_state=42+r).split(US.index,US)] for r in range(3)]
LOW=[o for o in ORG if D[o].nunique()<=50]; HIGH=[o for o in ORG if o not in LOW]
if ENC:
    cod=np.c_[tuple(pd.factorize(D[o].astype(str),sort=True)[0] for o in HIGH)].astype('float32') if HIGH else np.zeros((len(D),0),'float32')
    B=D[BEH].values.astype('float32'); F=np.c_[D[PSY].values,pd.get_dummies(D[LOW].astype(str),dtype='float32').values].astype('float32')
    X=np.c_[B,F,cod]; nb=B.shape[1]; nf=nb+F.shape[1]; COL={'behav':slice(0,nb),'all, coded column kept':slice(0,X.shape[1]),'all, coded column dropped':slice(0,nf)}
def sample(i,s):
    r=np.random.RandomState(s); p=i[y[i]==1]; n=i[y[i]==0]; o=np.r_[p,r.choice(n,min(len(n),len(p)*50),replace=False)]; r.shuffle(o); return o
def job(j):
    r,k,f,sub=j; m=np.isin(u,UF[r][k]); a=np.where(~m)[0]; b=np.where(m)[0]; P=[]
    for s in range(3):
        t=sample(a,r*10+s)
        if f=='LR':
            from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
            q=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(X[t][:,COL[sub]],y[t]).predict_proba(X[b][:,COL[sub]])[:,1]
        else:
            from nets import Net
            q=Net(d=16 if f=='AE' else None,seed=42+s).fit(X[t][:,COL[sub]],y[t]).predict(X[b][:,COL[sub]])
        P.append(q)
    p=np.mean(P,0); return TAG,r,k,f,sub,roc_auc_score(y[b],p),average_precision_score(y[b],p)
if __name__=='__main__':
    print(TAG,len(D),y.sum(),len(US),'coded',HIGH,flush=True)
    if ENC:
        J=[(r,k,f,s) for r in range(3) for k in range(5) for f in('LR','NN','AE') for s in COL]
        with get_context('spawn').Pool(8) as P: R=list(P.imap_unordered(job,J))
        d=pd.DataFrame(R,columns='data rep fold model feats auc prauc'.split()); d.to_csv(f'enc_{TAG}.csv',index=False); print(d.groupby(['model','feats'])[['auc','prauc']].mean().round(4).to_string(),flush=True)
    else:
        from reid import reid
        e=pd.factorize(u)[0]; Z=D[BEH].values.astype('float32'); b4=(D.d<pd.Timestamp(sys.argv[3])).values; R=[]
        for kind in('net','linear'):
            for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(u,yB)): R.append((TAG,'random',kind,k,*reid(Z,e,yB,a,b,kind))); print(R[-1],flush=True)
            R.append((TAG,'later days (from '+sys.argv[3]+')',kind,0,*reid(Z,e,yB,np.where(b4)[0],np.where(~b4)[0],kind))); print(R[-1],flush=True)
        d=pd.DataFrame(R,columns='data test probe fold top1 top5 chance id_auc id_ap n'.split()); d.to_csv(f'reid_{TAG}.csv',index=False); print(d.groupby(['test','probe'])[['top1','top5','chance','id_auc','id_ap']].mean().round(4).to_string())
    print('DONE',TAG,ENC,flush=True)
