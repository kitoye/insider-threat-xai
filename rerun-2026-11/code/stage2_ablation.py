"""Stage 2: AE bottleneck ablation d in {8,16,24,32} + no-AE control (MLP head on all 37
standardised inputs) under the same 5 stratified folds; per-feature reconstruction on the
single split for each d."""
from common import *

X, y, feats = load()
Xtr, Xte, ytr, yte = split(X, y)
out = {'ablation_folds': {}, 'recon': {}}
if os.path.exists(f'{RES}/stage2.json'):
    out = json.load(open(f'{RES}/stage2.json')); out.setdefault('recon', {})  # resume after sandbox restart
configs = [8, 16, 24, 32, None]
for d in configs:
    key = 'none' if d is None else str(d)
    out['ablation_folds'].setdefault(key, [])
    for k, (tr, te) in enumerate(folds(X, y)):
        if k < len(out['ablation_folds'][key]): continue
        t = time.time(); m = AEMLP(d).fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        r = metrics(y[te], (p >= 0.5).astype(int), p)
        if d is not None:
            r['ae_train_mse'] = m.ae_loss; r['ae_val_mse'] = m.ae_val_loss
        out['ablation_folds'][key].append(r)
        log('ABL d=', key, 'fold', k + 1, 'rec', round(r['recall'], 4), 'auc', round(r['roc_auc'], 4), f'{time.time()-t:.0f}s')
        save_json(out, 'stage2.json')

# per-feature reconstruction quality on the held-out test split
for d in [8, 16, 24, 32]:
    if str(d) in out['recon']: continue
    m = AEMLP(d).fit(Xtr, ytr)
    Xs = m.scaler.transform(Xte); R = m.reconstruct(Xte)
    sse = ((Xs - R) ** 2).sum(0); sst = ((Xs - Xs.mean(0)) ** 2).sum(0)
    r2 = 1 - sse / np.where(sst == 0, np.nan, sst)
    p = m.predict_proba(Xte)[:, 1]
    out['recon'][str(d)] = {'per_feature_r2': dict(zip(feats, [float(v) for v in r2])),
                            'per_feature_mse': dict(zip(feats, [float(v) for v in (sse / len(Xs))])),
                            'test_metrics': metrics(yte, (p >= 0.5).astype(int), p)}
    log('recon d=', d, 'mean r2', np.nanmean(r2))
    save_json(out, 'stage2.json')
log('STAGE2 DONE')
