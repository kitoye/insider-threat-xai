"""Attach employee_id to each Final_ITD.csv row (for the employee-grouped leakage check)."""
import os
import pandas as pd, numpy as np
BASE = os.environ.get('ITD_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.preprocessing import StandardScaler
d = pd.read_csv(BASE + '/data/data.csv'); f = pd.read_csv(BASE + '/data/Final_ITD.csv')
for raw, new in [('first_entry_time', 'first_entry_minutes'), ('last_exit_time', 'last_exit_minutes')]:
    t = pd.to_datetime(d[raw], format='%H:%M', errors='coerce'); m = t.dt.hour * 60 + t.dt.minute
    d[new] = m.fillna(m.median())
feats = list(f.columns[:-1]); T = 'is_emp_malicious'
pos = d[d[T] == 1]; neg = d[d[T] == 0]
b = pd.concat([pos, neg.sample(len(pos), random_state=42)])
Z = pd.DataFrame(StandardScaler().fit_transform(b[feats]), columns=feats); Z[T] = b[T].values
key = lambda D: D.round(4).astype(str).agg('|'.join, axis=1)
kz = key(Z).values; kf = key(f).values
m = pd.DataFrame({'k': kz, 'emp': b.employee_id.values})
amb = m.groupby('k').emp.nunique(); print('ambiguous keys', int((amb > 1).sum()))
lut = m.groupby('k').emp.first()
grp = lut.loc[kf].values
pd.DataFrame({'employee_id': grp}).to_csv(BASE + '/data/final_itd_employee_ids.csv', index=False)
print('employees in balanced set', len(set(grp)), 'malicious employees', f[T].groupby(grp).max().sum())
amb_keys = set(amb[amb > 1].index)
n_rows = int(sum(1 for k in kf if k in amb_keys))
import json
json.dump({'ambiguous_keys': int(len(amb_keys)), 'ambiguous_rows': n_rows,
           'employees_in_balanced': int(len(set(grp)))}, open(BASE + '/results/group_mapping.json', 'w'))
print('ambiguous rows', n_rows)
