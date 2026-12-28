"""Does a leakage-safe TIME split catch identity leakage? Train on earlier days, test on later days (natural 4.98% prevalence).
chrono: same employees both sides. chrono+disjoint: later days of employees never seen in training. 3 cut-offs, 5 employee folds."""
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
D=pd.read_pickle('work/full.pkl'); F=list(D.columns[3:]); assert len(F)==37
day=D.groupby('employee_id').cumcount().values; X=D[F].astype(float).values; y=D.is_emp_malicious.values; e=D.employee_id.values
S={'all':list(range(37)),'fixed6':list(range(6)),'behav31':list(range(6,37))}
E=pd.DataFrame({'e':e,'y':y}).groupby('e').y.first()
def rfit(m,X,y): return m.fit(X,y)
M={'XGB published':lambda:XGBClassifier(n_estimators=300,max_depth=7,learning_rate=.2,subsample=.8,random_state=42,n_jobs=2,eval_metric='logloss'),
'XGB tuned':lambda:XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.02,subsample=.8,colsample_bytree=.3,random_state=42,n_jobs=2),
'RF tuned':lambda:RandomForestClassifier(200,max_depth=12,max_samples=.3,random_state=42,n_jobs=2),
'LogReg':lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=.1))}
R=[]
for cut in (90,120,150):
    for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(E.index,E)):
        tr_e=np.isin(e,E.index[a]); rng=np.random.RandomState(k)
        tr=np.where(tr_e&(day<cut))[0]; p=tr[y[tr]==1]; n=rng.choice(tr[y[tr]==0],len(p),replace=False); tr=np.r_[p,n]; rng.shuffle(tr)
        T={'time split, same employees':np.where(tr_e&(day>=cut))[0],'time split, new employees':np.where(~tr_e&(day>=cut))[0]}
        for m,mk in M.items():
            for s,c in S.items():
                q=mk().fit(X[tr][:,c],y[tr])
                for t,i in T.items():
                    z=q.predict_proba(X[i][:,c])[:,1]; o=np.argsort(-z,kind='stable')[:len(z)//100]
                    R.append((m,s,t,cut,k,roc_auc_score(y[i],z),average_precision_score(y[i],z),y[i][o].mean(),y[i][o].sum()/y[i].sum()))
d=pd.DataFrame(R,columns='model feats test cut fold auc prauc prec1 rec1'.split()); d.to_csv('work/timesplit.csv',index=False)
print(d.groupby(['model','feats','test'])[['auc','prauc','prec1','rec1']].mean().round(3).to_string())
print(d.groupby(['model','feats','test','cut']).auc.mean().unstack().round(3).to_string())
