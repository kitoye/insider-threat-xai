"""Rebuild Final_ITD.csv (29,880 x 38) from insider_threat_dataset.csv (299,880 x 48) and
check it against the file used in the experiments. Verified 2026-11-01."""
import os
import pandas as pd, numpy as np
BASE = os.environ.get('ITD_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.preprocessing import StandardScaler
d = pd.read_csv(BASE + '/data/data.csv')
f = pd.read_csv(BASE + '/data/Final_ITD.csv')
for raw, new in [('first_entry_time', 'first_entry_minutes'), ('last_exit_time', 'last_exit_minutes')]:
    t = pd.to_datetime(d[raw], format='%H:%M', errors='coerce')
    m = t.dt.hour * 60 + t.dt.minute
    d[new] = m.fillna(m.median())          # full-dataset median (491 and 1020 min)
feats = list(f.columns[:-1]); T = 'is_emp_malicious'
dropped = [c for c in d.columns if c not in feats + [T]]
pos = d[d[T] == 1]; neg = d[d[T] == 0]
b = pd.concat([pos, neg.sample(len(pos), random_state=42)])
Z = pd.DataFrame(StandardScaler().fit_transform(b[feats]), columns=feats); Z[T] = b[T].values
key = lambda D: D.round(4).astype(str).agg('|'.join, axis=1)
kz = key(Z).value_counts(); kf = key(f).value_counts()
a, c = kz.align(kf, fill_value=0)
print('raw', d.shape, 'positives', int(d[T].sum()), f'({d[T].mean():.4%})')
print('dropped columns', dropped)
print('balanced', Z.shape, 'rows matching Final_ITD.csv:', int(np.minimum(a, c).sum()), 'of', len(f))
