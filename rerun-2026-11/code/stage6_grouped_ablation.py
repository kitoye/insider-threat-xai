"""Stage 6: bottleneck ablation under employee-grouped 5-fold CV (d=16 comes from stage 5)."""
from common import *
from sklearn.model_selection import StratifiedGroupKFold

X, y, feats = load()
g = pd.read_csv(f'{BASE}/data/final_itd_employee_ids.csv').employee_id.values
sgk = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, g))
out = {'grouped_ablation_folds': {}}
if os.path.exists(f'{RES}/stage6.json'): out = json.load(open(f'{RES}/stage6.json'))  # resume
for d in [8, 24, 32, None]:
    key = 'none' if d is None else str(d); out['grouped_ablation_folds'].setdefault(key, [])
    for k, (tr, te) in enumerate(sgk):
        if k < len(out['grouped_ablation_folds'][key]): continue
        m = AEMLP(d).fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        out['grouped_ablation_folds'][key].append(metrics(y[te], (p >= 0.5).astype(int), p))
        log('GABL', key, k + 1, {a: round(v, 4) for a, v in out['grouped_ablation_folds'][key][-1].items()})
        save_json(out, 'stage6.json')
log('STAGE6 DONE')
