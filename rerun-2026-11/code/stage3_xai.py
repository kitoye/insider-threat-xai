"""Stage 3: SHAP (all four models), LIME, SHAP-vs-LIME agreement, cross-model agreement."""
from common import *
import joblib, shap, sys
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr, kendalltau

N_SHAP = int(sys.argv[1]) if len(sys.argv) > 1 else 500
N_LIME = int(sys.argv[2]) if len(sys.argv) > 2 else 100
N_BG = 50; MAX_EVALS = 300; LIME_SAMPLES = 2000

X, y, feats = load(); M = len(feats)
Xtr, Xte, ytr, yte = split(X, y)
rng = np.random.RandomState(SEED)
# stratified explanation subset of the test split
idx = np.concatenate([rng.choice(np.where(yte == c)[0], N_SHAP // 2, replace=False) for c in (0, 1)])
rng.shuffle(idx)
Xs = Xte[idx]; ys = yte[idx]
bg = Xtr[np.random.RandomState(SEED).choice(len(Xtr), N_BG, replace=False)]

models = {'Random Forest': joblib.load(f'{RES}/models/Random_Forest.joblib'),
          'XGBoost': joblib.load(f'{RES}/models/XGBoost.joblib'),
          'MLP': joblib.load(f'{RES}/models/MLP.joblib')}
import tensorflow as tf
ae = AEMLP(16)
ae.scaler = joblib.load(f'{RES}/models/ae16_scaler.joblib')
ae.encoder = tf.keras.models.load_model(f'{RES}/models/ae16_encoder.keras')
ae.mlp = tf.keras.models.load_model(f'{RES}/models/ae16_mlp.keras')
models['AE-MLP'] = ae
# fast fixed-graph forward pass for explanation calls (avoids Keras predict() retracing; same weights)
def _ae_proba(Z):
    Zs = ae.scaler.transform(np.asarray(Z, dtype='float64')).astype('float32')
    p = ae.mlp(ae.encoder(Zs, training=False), training=False).numpy().ravel().astype('float64')
    return np.c_[1 - p, p]
ae.predict_proba = _ae_proba
fprob = {k: (lambda m: (lambda Z: m.predict_proba(np.asarray(Z, dtype='float64'))[:, 1]))(m) for k, m in models.items()}

out = {'config': dict(n_shap=N_SHAP, n_lime=N_LIME, n_background=N_BG, perm_max_evals=MAX_EVALS,
                      lime_samples=LIME_SAMPLES, explainers={'Random Forest': 'TreeExplainer (path-dependent), P(malicious)',
                      'XGBoost': 'TreeExplainer (path-dependent), log-odds', 'MLP': 'PermutationExplainer, P(malicious)',
                      'AE-MLP': 'PermutationExplainer on raw 37 inputs through scaler+encoder+MLP, P(malicious)'}),
       'explained_idx_in_test': idx.tolist()}
SV = {}
for name, m in models.items():
    t = time.time()
    cache = f'{RES}/shap_values_{name.replace(" ", "_")}.npy'
    if os.path.exists(cache):  # resume after sandbox restart
        SV[name] = np.load(cache); log('SHAP cached', name); continue
    if name in ('Random Forest', 'XGBoost'):
        e = shap.TreeExplainer(m)
        v = e.shap_values(Xs)
        if isinstance(v, list): v = v[1]
        v = np.asarray(v)
        if v.ndim == 3: v = v[:, :, 1]
    else:
        e = shap.PermutationExplainer(fprob[name], shap.maskers.Independent(bg, max_samples=N_BG), seed=SEED)
        v = e(Xs, max_evals=MAX_EVALS, silent=True).values
    SV[name] = v
    np.save(f'{RES}/shap_values_{name.replace(" ", "_")}.npy', v)
    log('SHAP', name, v.shape, f'{time.time()-t:.0f}s')

glob = {k: np.abs(v).mean(0) for k, v in SV.items()}
out['shap_global'] = {k: dict(zip(feats, map(float, g))) for k, g in glob.items()}
pd.DataFrame(glob, index=feats).to_csv(f'{RES}/shap_global_importance.csv')

def top(v, k=10): return set(np.argsort(-np.abs(v))[:k])
def agree(a, b):
    a = np.abs(a); b = np.abs(b)
    return dict(top10_overlap=len(top(a) & top(b)) / 10, top5_overlap=len(top(a, 5) & top(b, 5)) / 5,
                spearman=float(spearmanr(a, b)[0]), kendall=float(kendalltau(a, b)[0]))

names = list(models)
out['cross_model_shap'] = {f'{a} vs {b}': agree(glob[a], glob[b]) for i, a in enumerate(names) for b in names[i+1:]}

# ---- LIME
lex = LimeTabularExplainer(Xtr, feature_names=feats, class_names=['normal', 'malicious'],
                           discretize_continuous=True, random_state=SEED, mode='classification')
LW = {}
for name in names:
    t = time.time(); W = np.zeros((N_LIME, M))
    pf = (lambda m: (lambda Z: m.predict_proba(np.asarray(Z, dtype='float64'))))(models[name])
    for i in range(N_LIME):
        ex = lex.explain_instance(Xs[i], pf, num_features=M, num_samples=LIME_SAMPLES, labels=(1,))
        for j, w in ex.as_map()[1]: W[i, j] = w
    LW[name] = W; np.save(f'{RES}/lime_weights_{name.replace(" ", "_")}.npy', W)
    log('LIME', name, f'{time.time()-t:.0f}s')

out['shap_vs_lime'] = {}
for name in names:
    loc = [agree(SV[name][i], LW[name][i]) for i in range(N_LIME)]
    g_l = np.abs(LW[name]).mean(0); g_s = np.abs(SV[name][:N_LIME]).mean(0)
    out['shap_vs_lime'][name] = {
        'local_mean': {k: float(np.mean([d[k] for d in loc])) for k in loc[0]},
        'local_sd': {k: float(np.std([d[k] for d in loc])) for k in loc[0]},
        'global_same_instances': agree(g_s, g_l),
        'lime_global': dict(zip(feats, map(float, g_l)))}
pd.DataFrame({k: np.abs(v).mean(0) for k, v in LW.items()}, index=feats).to_csv(f'{RES}/lime_global_importance.csv')

# ---- case studies: malicious instances caught by XGBoost but missed by AE-MLP
pX = fprob['XGBoost'](Xs); pA = fprob['AE-MLP'](Xs)
cases = [i for i in range(N_LIME) if ys[i] == 1 and pX[i] >= 0.5 and pA[i] < 0.5][:3]
out['cases'] = []
for i in cases:
    c = {'test_index': int(idx[i]), 'p_xgb': float(pX[i]), 'p_ae': float(pA[i])}
    for name in ('XGBoost', 'AE-MLP'):
        o = np.argsort(-np.abs(SV[name][i]))[:5]
        c[f'shap_top5_{name}'] = [(feats[j], float(SV[name][i, j])) for j in o]
        o = np.argsort(-np.abs(LW[name][i]))[:5]
        c[f'lime_top5_{name}'] = [(feats[j], float(LW[name][i, j])) for j in o]
    out['cases'].append(c)
out['n_lime_subset_malicious'] = int(ys[:N_LIME].sum())
out['n_caught_xgb_missed_ae_in_lime_subset'] = int(sum(1 for i in range(N_LIME) if ys[i] == 1 and pX[i] >= 0.5 and pA[i] < 0.5))
save_json(out, 'stage3.json')
log('STAGE3 DONE')
