"""Stage 1: single-split test + 5-fold CV for RF, XGBoost, MLP; AE-MLP d=16 single split."""
from common import *
import joblib

X, y, feats = load()
Xtr, Xte, ytr, yte = split(X, y)
log('data', X.shape, 'train', Xtr.shape, 'test', Xte.shape)
out = {'single_split': {}, 'confusion': {}, 'cv_folds': {}}
preds = {'y_test': yte.tolist()}

builders = {'Random Forest': build_rf, 'XGBoost': build_xgb, 'MLP': build_mlp}
for name, b in builders.items():
    t = time.time(); m = b().fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]; yp = (p >= 0.5).astype(int)
    out['single_split'][name] = metrics(yte, yp, p); out['confusion'][name] = cm(yte, yp)
    preds[name] = p.tolist()
    joblib.dump(m, f'{RES}/models/{name.replace(" ", "_")}.joblib')
    log(name, out['single_split'][name], f'{time.time()-t:.0f}s')

t = time.time(); ae = AEMLP(16).fit(Xtr, ytr)
p = ae.predict_proba(Xte)[:, 1]; yp = (p >= 0.5).astype(int)
out['single_split']['AE-MLP'] = metrics(yte, yp, p); out['confusion']['AE-MLP'] = cm(yte, yp)
preds['AE-MLP'] = p.tolist()
ae.ae.save(f'{RES}/models/ae16_autoencoder.keras'); ae.encoder.save(f'{RES}/models/ae16_encoder.keras')
ae.mlp.save(f'{RES}/models/ae16_mlp.keras'); joblib.dump(ae.scaler, f'{RES}/models/ae16_scaler.joblib')
log('AE-MLP', out['single_split']['AE-MLP'], f'{time.time()-t:.0f}s')
save_json(out, 'stage1_partial.json'); save_json(preds, 'test_predictions.json')

for name, b in builders.items():
    out['cv_folds'][name] = []
    for k, (tr, te) in enumerate(folds(X, y)):
        m = b().fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        out['cv_folds'][name].append(metrics(y[te], (p >= 0.5).astype(int), p))
        log('CV', name, k + 1, out['cv_folds'][name][-1]['roc_auc'])
    save_json(out, 'stage1.json')
save_json(out, 'stage1.json')
log('STAGE1 DONE')
