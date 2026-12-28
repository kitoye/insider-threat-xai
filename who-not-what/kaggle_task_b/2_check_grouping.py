import pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score,recall_score
from xgboost import XGBClassifier
b=pd.read_pickle('work/b.pkl').sample(frac=1,random_state=42).reset_index(drop=True); b.to_pickle('work/bal.pkl')
T='is_emp_malicious'; F=list(b.columns[4:-1]); y=b[T].values
X=StandardScaler().fit_transform(b[F].astype(float))
P=dict(objective='binary:logistic',eval_metric='logloss',n_estimators=300,max_depth=7,learning_rate=.2,subsample=.8,colsample_bytree=1.,gamma=0,random_state=42,n_jobs=2)
true=b.employee_id.values
for nm,g in [('old',b.old.values),('true',true)]:
    r=[]
    for a,t in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g):
        p=XGBClassifier(**P).fit(X[a],y[a]).predict_proba(X[t])[:,1]
        sh=np.isin(true[t],true[a]); r.append((round(roc_auc_score(y[t],p),4),round(recall_score(y[t],p>=.5),4),len(t),int(y[t].sum()),'rows of truly shared emps',int(sh.sum())))
    print(nm,np.mean([q[0] for q in r]).round(4)); [print('  ',q) for q in r]
