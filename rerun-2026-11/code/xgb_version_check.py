import os, sys, json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import common as C, xgboost
from xgboost import XGBClassifier
X,y,f=C.load(); a,b,c,d=C.split(X,y)
m=XGBClassifier(**C.XGB_PARAMS).fit(a,c); pr=m.predict_proba(b)[:,1]
r=C.metrics(d,(pr>=0.5).astype(int),pr); r['xgboost_version']=xgboost.__version__
json.dump(r,open(f'{C.BASE}/results/xgb_version_check_{xgboost.__version__}.json','w'),indent=1); print(r)
