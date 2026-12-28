import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import time,numpy as np,pandas as pd
from nets import Net
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,recall_score
b=pd.read_pickle('work/bal.pkl'); y=b.is_emp_malicious.values; F=list(b.columns[4:-1]); X=StandardScaler().fit_transform(b[F].astype(float))
for d,ref in [(8,'.6629/.8403'),(16,'.6879/.8671'),(32,'.7358/.8875'),(None,'.7578/.9058')]:
    r=[];t0=time.time()
    for a,t in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
        p=Net(d).fit(X[a],y[a]).predict(X[t]); r.append((recall_score(y[t],p>=.5),roc_auc_score(y[t],p)))
    print(d,np.mean(r,0).round(4),'sd',np.std(r,0).round(4),'paper',ref,round(time.time()-t0,1),'s/5 folds',flush=True)
