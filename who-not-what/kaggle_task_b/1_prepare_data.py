"""Usage: python 1_prepare_data.py insider_threat_dataset.csv   (writes work/b.pkl and work/full.pkl)"""
import pandas as pd,numpy as np,json,os,sys; os.makedirs('work',exist_ok=True)
from sklearn.preprocessing import StandardScaler
d=pd.read_csv(sys.argv[1]); print(d.shape); print(d.dtypes.to_string()); 
R=json.load(open('../../rerun-2026-11/results/results.json')); feats=R['features']; T='is_emp_malicious'
for raw,new in [('first_entry_time','first_entry_minutes'),('last_exit_time','last_exit_minutes')]:
    t=pd.to_datetime(d[raw],format='%H:%M',errors='coerce'); m=t.dt.hour*60+t.dt.minute; print(new,m.median(),m.isna().mean()); d[new]=m.fillna(m.median())
print('missing',[f for f in feats if f not in d]); print(d[feats].isna().sum().sum())
print('emps',d.employee_id.nunique(),'mal',d[d[T]==1].employee_id.nunique(),'pos',d[T].sum(), 'label const',d.groupby('employee_id')[T].nunique().max(),'days',d.groupby('employee_id').size().describe()[['min','max']].tolist())
pos=d[d[T]==1]; neg=d[d[T]==0]; b=pd.concat([pos,neg.sample(len(pos),random_state=42)])
print('balanced',b.shape,'true employees',b.employee_id.nunique())
Z=pd.DataFrame(StandardScaler().fit_transform(b[feats].astype(float)),columns=feats).round(4).astype(str).agg('|'.join,axis=1).values
m=pd.DataFrame({'k':Z,'e':b.employee_id.values}); a=m.groupby('k').e.nunique(); amb=set(a[a>1].index); mask=m.k.isin(amb)
old=m.groupby('k').e.first().loc[Z].values
y=b[T].values
print('ambig keys',len(amb),'rows',mask.sum(),'old employees',len(set(old)),'WRONG ids',(old!=b.employee_id.values).sum(),'wrong among pos',((old!=b.employee_id.values)&(y==1)).sum())
st=[f for f in feats if d.groupby('employee_id')[f].nunique().max()==1]; print('static feats',st)
c=b[b[T]==0].groupby('employee_id').size(); print('normal rows/emp',c.describe().to_dict())
b[['employee_id','date',T,'is_malicious']+feats].assign(old=old).to_pickle('work/b.pkl'); d[['employee_id',T,'is_malicious']+feats].to_pickle('work/full.pkl')
print(d.head(2).T.to_string()); print(R['group_mapping'])
