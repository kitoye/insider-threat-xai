"""Stage 5: leakage check. Same models, but 5-fold StratifiedGroupKFold by employee, so no
employee contributes days to both training and test folds."""
from common import *
from sklearn.model_selection import StratifiedGroupKFold

X, y, feats = load()
g = pd.read_csv(f'{BASE}/data/final_itd_employee_ids.csv').employee_id.values
sgk = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, g))
out = {'grouped_cv_folds': {}, 'fold_info': []}
for tr, te in sgk:
    out['fold_info'].append(dict(n_test=int(len(te)), test_pos=int(y[te].sum()),
                                 test_employees=int(len(set(g[te]))),
                                 test_malicious_employees=int(len(set(g[te][y[te] == 1]))),
                                 shared_employees=int(len(set(g[tr]) & set(g[te])))))
log(out['fold_info'])
bld = {'Random Forest': build_rf, 'XGBoost': build_xgb, 'MLP': build_mlp, 'AE-MLP': lambda: AEMLP(16)}
for name, b in bld.items():
    out['grouped_cv_folds'][name] = []
    for k, (tr, te) in enumerate(sgk):
        m = b().fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        out['grouped_cv_folds'][name].append(metrics(y[te], (p >= 0.5).astype(int), p))
        log('GCV', name, k + 1, {a: round(v, 4) for a, v in out['grouped_cv_folds'][name][-1].items()})
        save_json(out, 'stage5.json')
log('STAGE5 DONE')
