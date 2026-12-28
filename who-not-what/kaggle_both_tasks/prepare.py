"""Usage: python prepare.py insider_threat_dataset.csv   (writes d.pkl and f.json, read by the other scripts here)
Adds entry and exit time in minutes, with the median where the time is missing. Nothing else is changed."""
import sys,json,pandas as pd
D=pd.read_csv(sys.argv[1])
for raw,new in (('first_entry_time','first_entry_minutes'),('last_exit_time','last_exit_minutes')):
    t=pd.to_datetime(D[raw],format='%H:%M',errors='coerce'); m=t.dt.hour*60+t.dt.minute; D[new]=m.fillna(m.median())
D.to_pickle('d.pkl'); json.dump(json.load(open('../../rerun-2026-11/results/results.json'))['features'],open('f.json','w')); print(D.shape)
