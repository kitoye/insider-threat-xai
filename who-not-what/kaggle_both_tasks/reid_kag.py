import numpy as np,pandas as pd,kag_taskA as K,time
from reid import reid
from sklearn.model_selection import StratifiedKFold
e=pd.factorize(K.e)[0]; X=K.X[:,K.S['behav']]; y=K.Y['B']; R=[]; t=time.time()
for kind in('net','linear'):
    for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(e,y)): R.append(('Kaggle','random',kind,k,*reid(X,e,y,a,b,kind))); print(R[-1],round(time.time()-t),flush=True)
    R.append(('Kaggle','later days (from day 120)',kind,0,*reid(X,e,y,np.where(K.day<120)[0],np.where(K.day>=120)[0],kind))); print(R[-1],flush=True)
d=pd.DataFrame(R,columns='data test probe fold top1 top5 chance id_auc id_ap n'.split()); d.to_csv('reid_kaggle.csv',index=False); print(d.groupby(['test','probe'])[['top1','top5','chance','id_auc','id_ap']].mean().round(4).to_string())
