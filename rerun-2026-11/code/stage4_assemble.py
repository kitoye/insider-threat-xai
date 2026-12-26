"""Stage 4: assemble results.json, CSVs and figures from stage1/2/3/5 outputs.
Bootstrap CIs (1,000 resamples of the test split, seed 42), Wilcoxon tests, ablation
summaries, reconstruction-vs-importance analysis."""
from common import *
import platform, sklearn, xgboost, scipy, shap, lime
from scipy.stats import wilcoxon, spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
import tensorflow as tf

X, y, feats = load()
s1 = json.load(open(f'{RES}/stage1.json')); s2 = json.load(open(f'{RES}/stage2.json'))
# per-feature R^2: recompute from stored MSE and the test-split variance of each standardized feature;
# a feature that is constant in the test split (variance < 1e-12) gets NaN instead of a meaningless huge negative value
_Xtr, _Xte, _, _ = split(X, y)
_Xs = StandardScaler().fit(_Xtr).transform(_Xte); _var = _Xs.var(0)
for _d, _r in s2.get('recon', {}).items():
    _r['per_feature_r2'] = {f: (float(1 - _r['per_feature_mse'][f] / _var[j]) if _var[j] > 1e-12 else float('nan')) for j, f in enumerate(feats)}
s3 = json.load(open(f'{RES}/stage3.json')) if os.path.exists(f'{RES}/stage3.json') else None
s5 = json.load(open(f'{RES}/stage5.json')) if os.path.exists(f'{RES}/stage5.json') else None
P = json.load(open(f'{RES}/test_predictions.json')); yte = np.array(P['y_test'])
MODELS = ['Random Forest', 'XGBoost', 'MLP', 'AE-MLP']; METS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

R = {'meta': {'run_date': time.strftime('%Y-%m-%d'), 'seed': SEED, 'python': platform.python_version(),
              'sklearn': sklearn.__version__, 'xgboost': xgboost.__version__, 'tensorflow': tf.__version__,
              'shap': shap.__version__, 'scipy': scipy.__version__,
              'data_file': 'Final_ITD.csv (Drive id 1RxOvtaiS0cXdTiz22QZjYIvItvmu1Dk4); rebuilt from insider_threat_dataset.csv (Drive id 1ZJBu8_YWrxFK14--xlvcOvDDBR6Ridz_) by code/build_dataset.py, 29,880/29,880 rows identical',
              'raw_records': 299880, 'raw_positive_records': 14940, 'raw_employees': 1666, 'malicious_employees': 83,
              'balanced_records': int(len(y)), 'features': len(feats), 'train': 23904, 'test': 5976,
              'scaling': 'z-score (StandardScaler) on the balanced set, as present in the data file; MLP and AE-MLP re-standardise on each training fold',
              'hyperparameters': {'Random Forest': {k: v for k, v in RF_PARAMS.items() if k != 'n_jobs'},
                                  'XGBoost': {k: v for k, v in XGB_PARAMS.items() if k != 'n_jobs'},
                                  'MLP': 'StandardScaler + MLPClassifier(128,), relu, adam, alpha=1e-4, lr=1e-3, max_iter=500',
                                  'AE-MLP': 'AE 37-32-d-32-37 (ReLU, linear out), MSE, Adam 1e-3, 50 epochs, batch 32, val 0.1; MLP d-32-16-1, BCE, 50 epochs, batch 32, val 0.1'}},
     'features': feats}
R['meta'].update({'raw_positive_days_flagged_is_malicious': 7442, 'entry_exit_median_minutes': [491, 1020],
                  'raw_check_note': 'computed from data.csv on 2026-11-01: 180 records per employee; 7,442 of 14,940 positive records have is_malicious=1; medians of first entry / last exit in minutes',
                  'run_files': ['stage1.json', 'stage2.json', 'stage3.json', 'stage5.json', 'stage6.json', 'test_predictions.json']})
gm = json.load(open(f'{RES}/group_mapping.json'))
R['ambiguous_rows'] = gm['ambiguous_rows']; R['group_mapping'] = gm
R['meta']['xgboost_version_check'] = {v: json.load(open(f'{RES}/xgb_version_check_{v}.json')) for v in ['2.1.4', '3.0.2', '3.4.1']}
R['meta']['baseline_reference_ejcsit_test'] = {'XGBoost': [0.8944, 0.8888, 0.9016, 0.8952, 0.9691], 'AE-MLP': [0.7877, 0.8681, 0.6784, 0.7616, 0.8704],
    'note': 'Table 1 of EJCSIT 14(2) 2026 (ej.txt), order acc/prec/rec/f1/auc'}

# ---- single split + bootstrap
R['single_split'] = s1['single_split']; R['confusion'] = s1['confusion']
rng = np.random.RandomState(SEED); B = 1000; n = len(yte)
boot_idx = [rng.randint(0, n, n) for _ in range(B)]
probs = {m: np.array(P[m]) for m in MODELS}
bs = {m: {k: [] for k in METS} for m in MODELS}
for ix in boot_idx:
    for m in MODELS:
        p = probs[m][ix]; r = metrics(yte[ix], (p >= 0.5).astype(int), p)
        for k in METS: bs[m][k].append(r[k])
R['bootstrap_ci95'] = {m: {k: [float(np.percentile(bs[m][k], 2.5)), float(np.percentile(bs[m][k], 97.5))] for k in METS} for m in MODELS}
R['bootstrap_paired_diff_ci95'] = {}
for a, b in [('XGBoost', 'Random Forest'), ('XGBoost', 'MLP'), ('XGBoost', 'AE-MLP'), ('MLP', 'AE-MLP'), ('Random Forest', 'AE-MLP')]:
    R['bootstrap_paired_diff_ci95'][f'{a} - {b}'] = {k: {'diff': R['single_split'][a][k] - R['single_split'][b][k],
        'ci': [float(np.percentile(np.array(bs[a][k]) - np.array(bs[b][k]), 2.5)), float(np.percentile(np.array(bs[a][k]) - np.array(bs[b][k]), 97.5))]} for k in ['recall', 'f1', 'roc_auc']}

# ---- CV
cvf = dict(s1['cv_folds']); cvf['AE-MLP'] = s2['ablation_folds']['16']
R['cv_folds'] = cvf
R['cv_summary'] = {m: {k: {'mean': float(np.mean([f[k] for f in cvf[m]])), 'sd': float(np.std([f[k] for f in cvf[m]]))} for k in METS} for m in MODELS}
R['cv_note'] = 'sd is population SD (ddof=0) over 5 folds; AE-MLP CV row = ablation d=16 run (same folds).'
R['wilcoxon_cv'] = {}
for i, a in enumerate(MODELS):
    for b in MODELS[i + 1:]:
        row = {}
        for k in ['roc_auc', 'f1', 'recall']:
            va = np.array([f[k] for f in cvf[a]]); vb = np.array([f[k] for f in cvf[b]])
            w, p = wilcoxon(va, vb); row[k] = {'W': float(w), 'p': float(p), 'wins_a': int((va > vb).sum())}
        R['wilcoxon_cv'][f'{a} vs {b}'] = row

# ---- ablation
abl = s2['ablation_folds']; keys = ['8', '16', '24', '32', 'none']
R['ablation_folds'] = abl
R['ablation_summary'] = {}
for k in keys:
    if k not in abl or len(abl[k]) < 5: continue
    row = {m: {'mean': float(np.mean([f[m] for f in abl[k]])), 'sd': float(np.std([f[m] for f in abl[k]]))} for m in METS}
    if k != 'none':
        row['compression_ratio'] = 37 / int(k)
        row['ae_val_mse'] = {'mean': float(np.mean([f['ae_val_mse'] for f in abl[k]])), 'sd': float(np.std([f['ae_val_mse'] for f in abl[k]]))}
    R['ablation_summary'][k] = row
R['wilcoxon_ablation'] = {}
for a, b in [('8', '16'), ('16', '24'), ('24', '32'), ('8', '32'), ('32', 'none'), ('16', 'none')]:
    if a in R['ablation_summary'] and b in R['ablation_summary']:
        row = {}
        for m in ['recall', 'roc_auc', 'f1']:
            va = np.array([f[m] for f in abl[a]]); vb = np.array([f[m] for f in abl[b]])
            w, p = wilcoxon(va, vb); row[m] = {'W': float(w), 'p': float(p), 'wins_b': int((vb > va).sum())}
        R['wilcoxon_ablation'][f'd={a} vs d={b}'] = row
if 'recon' in s2: R['reconstruction'] = s2['recon']

# ---- XAI
if s3:
    for k in ['config', 'shap_global', 'cross_model_shap', 'shap_vs_lime', 'cases', 'n_lime_subset_malicious', 'n_caught_xgb_missed_ae_in_lime_subset']:
        R[k] = s3[k]
    R['shap_top10'] = {m: sorted(s3['shap_global'][m], key=lambda f: -s3['shap_global'][m][f])[:10] for m in MODELS}
    R['lime_top10'] = {m: sorted(s3['shap_vs_lime'][m]['lime_global'], key=lambda f: -s3['shap_vs_lime'][m]['lime_global'][f])[:10] for m in MODELS}
    # does the AE reconstruct the features the strong model relies on?
    if 'recon' in s2 and '16' in s2['recon']:
        r2 = s2['recon']['16']['per_feature_r2']; gx = s3['shap_global']['XGBoost']; ga = s3['shap_global']['AE-MLP']
        f_ok = [f for f in feats if r2[f] == r2[f]]
        R['recon_vs_importance_d16'] = {
            'spearman_r2_vs_xgb_shap': float(spearmanr([r2[f] for f in f_ok], [gx[f] for f in f_ok])[0]),
            'spearman_r2_vs_ae_shap': float(spearmanr([r2[f] for f in f_ok], [ga[f] for f in f_ok])[0]),
            'xgb_top10_r2': {f: r2[f] for f in R['shap_top10']['XGBoost']},
            'mean_r2_xgb_top10': float(np.mean([r2[f] for f in R['shap_top10']['XGBoost']])),
            'mean_r2_all': float(np.nanmean([r2[f] for f in f_ok])),
            'features_r2_below_0.5': sorted([f for f in f_ok if r2[f] < 0.5], key=lambda f: r2[f]),
            'note': 'R^2 of AE reconstruction per standardised feature on the test split, d=16; NaN for constant features'}
        # univariate discriminability
        Xtr, Xte, ytr, yte2 = split(X, y)
        from sklearn.metrics import roc_auc_score
        uni = {f: float(abs(roc_auc_score(ytr, Xtr[:, j]) - 0.5)) for j, f in enumerate(feats) if np.std(Xtr[:, j]) > 0}
        sparse = {f: float((Xtr[:, j] != np.median(Xtr[:, j])).mean()) for j, f in enumerate(feats)}
        R['feature_profile'] = {'univariate_abs_auc_minus_half_train': uni, 'fraction_nonmedian_train': sparse}
        fo = [f for f in f_ok if f in uni]
        R['recon_vs_importance_d16']['spearman_r2_vs_nonmedian_fraction'] = float(spearmanr([r2[f] for f in fo], [sparse[f] for f in fo])[0])
        R['recon_vs_importance_d16']['spearman_r2_vs_univariate_auc'] = float(spearmanr([r2[f] for f in fo], [uni[f] for f in fo])[0])
        R['recon_by_d_mean_r2'] = {d: float(np.nanmean(list(s2['recon'][d]['per_feature_r2'].values()))) for d in s2['recon']}
        R['recon_by_d_mean_r2_xgb_top10'] = {d: float(np.mean([s2['recon'][d]['per_feature_r2'][f] for f in R['shap_top10']['XGBoost']])) for d in s2['recon']}
if s5:
    g = s5['grouped_cv_folds']
    R['grouped_cv_fold_info'] = s5['fold_info']
    R['grouped_cv_summary'] = {m: {k: {'mean': float(np.mean([f[k] for f in g[m]])), 'sd': float(np.std([f[k] for f in g[m]]))} for k in METS} for m in g if len(g[m]) == 5}
    R['grouped_cv_folds'] = g

s6 = json.load(open(f'{RES}/stage6.json')) if os.path.exists(f'{RES}/stage6.json') else None
if s6 and s5:
    ga = dict(s6['grouped_ablation_folds'])
    if len(s5['grouped_cv_folds'].get('AE-MLP', [])) == 5: ga['16'] = s5['grouped_cv_folds']['AE-MLP']
    R['grouped_ablation_folds'] = ga
    R['wilcoxon_grouped_ablation'] = {}
    for a, b in [('8', '16'), ('16', 'none'), ('24', 'none'), ('32', 'none')]:
        if a in ga and b in ga and len(ga[a]) == 5 and len(ga[b]) == 5:
            R['wilcoxon_grouped_ablation'][f'd={a} vs d={b}'] = {m: {'p': float(wilcoxon([f[m] for f in ga[a]], [f[m] for f in ga[b]])[1]), 'wins_a': int(sum(x[m] > y[m] for x, y in zip(ga[a], ga[b])))} for m in ['recall', 'roc_auc', 'f1']}
    R['grouped_ablation_summary'] = {k: {m: {'mean': float(np.mean([f[m] for f in v])), 'sd': float(np.std([f[m] for f in v]))} for m in METS} for k, v in ga.items() if len(v) == 5}

R['employee_constant_features'] = json.load(open(f'{RES}/employee_constant_features.json'))['employee_constant_features']
if 'shap_top10' in R:
    R['n_employee_constant_in_shap_top10'] = {m: sum(f in R['employee_constant_features'] for f in R['shap_top10'][m]) for m in MODELS}
    R['n_employee_constant_in_shap_top5'] = {m: sum(f in R['employee_constant_features'] for f in R['shap_top10'][m][:5]) for m in MODELS}
    R['n_employee_constant_in_lime_top10'] = {m: sum(f in R['employee_constant_features'] for f in R['lime_top10'][m]) for m in MODELS}
    R['chance_topk_overlap'] = {'top10': 10 / len(feats), 'top5': 5 / len(feats), 'note': 'expected overlap fraction of two random top-k sets out of 37 features'}
save_json(R, 'results.json')

# ---- CSVs
pd.DataFrame(R['single_split']).T.join(pd.DataFrame(R['confusion']).T).to_csv(f'{RES}/table_single_split.csv')
pd.DataFrame({m: {f'{k}_{s}': R['cv_summary'][m][k][s] for k in METS for s in ('mean', 'sd')} for m in MODELS}).T.to_csv(f'{RES}/table_cv.csv')
pd.DataFrame({m: {f'{k}_lo': R['bootstrap_ci95'][m][k][0] for k in METS} | {f'{k}_hi': R['bootstrap_ci95'][m][k][1] for k in METS} for m in MODELS}).T.to_csv(f'{RES}/table_bootstrap_ci.csv')
pd.DataFrame([{'pair': p, 'metric': k, **v} for p, r in R['wilcoxon_cv'].items() for k, v in r.items()]).to_csv(f'{RES}/table_wilcoxon_cv.csv', index=False)
pd.DataFrame({k: {f'{m}_{s}': R['ablation_summary'][k][m][s] for m in METS for s in ('mean', 'sd')} for k in R['ablation_summary']}).T.to_csv(f'{RES}/table_ablation.csv')
if s3:
    pd.DataFrame([{'pair': p, **v} for p, v in R['cross_model_shap'].items()]).to_csv(f'{RES}/table_cross_model_shap.csv', index=False)
    pd.DataFrame([{'model': m, **{f'local_{k}': v for k, v in R['shap_vs_lime'][m]['local_mean'].items()}, **{f'global_{k}': v for k, v in R['shap_vs_lime'][m]['global_same_instances'].items()}} for m in MODELS]).to_csv(f'{RES}/table_shap_vs_lime.csv', index=False)
if s5 and R.get('grouped_cv_summary'):
    pd.DataFrame({m: {f'{k}_{s}': R['grouped_cv_summary'][m][k][s] for k in METS for s in ('mean', 'sd')} for m in R['grouped_cv_summary']}).T.to_csv(f'{RES}/table_grouped_cv.csv')

# ---- figures
FIG = f'{RES}/figures'; plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for m in MODELS:
    fpr, tpr, _ = roc_curve(yte, probs[m]); ax.plot(fpr, tpr, lw=1.1, label=f"{m} (AUC {R['single_split'][m]['roc_auc']:.4f})")
ax.plot([0, 1], [0, 1], 'k:', lw=0.6); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate'); ax.legend(fontsize=6.5, loc='lower right')
fig.tight_layout(); fig.savefig(f'{FIG}/fig_roc.png', dpi=300); plt.close(fig)

ks = [k for k in ['8', '16', '24', '32'] if k in R['ablation_summary']]
if ks:
    fig, ax = plt.subplots(figsize=(3.4, 2.6)); xs = [int(k) for k in ks]
    for met, mk in [('recall', 'o-'), ('roc_auc', 's-'), ('precision', '^-')]:
        ax.errorbar(xs, [R['ablation_summary'][k][met]['mean'] for k in ks], yerr=[R['ablation_summary'][k][met]['sd'] for k in ks], fmt=mk, capsize=2, ms=3.5, lw=1, label=met.replace('roc_auc', 'ROC-AUC').capitalize() if met != 'roc_auc' else 'ROC-AUC')
    if 'none' in R['ablation_summary']:
        for met, c in [('recall', 'C0'), ('roc_auc', 'C1'), ('precision', 'C2')]:
            ax.axhline(R['ablation_summary']['none'][met]['mean'], color=c, ls=':', lw=0.8)
    ax.set_xticks(xs); ax.set_xlabel('Bottleneck size d (dotted: no autoencoder, 37 inputs)'); ax.set_ylabel('5-fold CV mean ± SD'); ax.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_ablation.png', dpi=300); plt.close(fig)

if s3:
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
    for ax, m in zip(axs.ravel(), MODELS):
        g = s3['shap_global'][m]; top = sorted(g, key=lambda f: -g[f])[:10][::-1]
        ax.barh(top, [g[f] for f in top], color='#3b6ea5'); ax.set_title(m, fontsize=8)
        ax.set_xlabel('mean |SHAP|' + (' (log-odds)' if m == 'XGBoost' else ' (probability)'), fontsize=7); ax.tick_params(labelsize=6.5)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_shap_global.png', dpi=300); plt.close(fig)
    # agreement heatmap
    labs = MODELS; Mx = np.eye(4)
    for i, a in enumerate(labs):
        for j, b in enumerate(labs):
            if i < j: Mx[i, j] = Mx[j, i] = s3['cross_model_shap'][f'{a} vs {b}']['spearman']
    fig, ax = plt.subplots(figsize=(3.4, 2.9)); im = ax.imshow(Mx, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(labs, rotation=30, ha='right'); ax.set_yticklabels(labs)
    for i in range(4):
        for j in range(4): ax.text(j, i, f'{Mx[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if Mx[i, j] > 0.6 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046); ax.set_title('Spearman rho of global mean |SHAP|', fontsize=8)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_shap_agreement.png', dpi=300); plt.close(fig)
    if 'recon' in s2 and '16' in s2['recon']:
        r2 = s2['recon']['16']['per_feature_r2']; gx = s3['shap_global']['XGBoost']
        fo = [f for f in feats if r2[f] == r2[f]]
        fig, ax = plt.subplots(figsize=(3.4, 2.7))
        ax.scatter([r2[f] for f in fo], [gx[f] for f in fo], s=10, color='#3b6ea5')
        for f in R['shap_top10']['XGBoost'][:6]:
            if f in fo: ax.annotate(f, (r2[f], gx[f]), fontsize=5.5, xytext=(3, 2), textcoords='offset points')
        ax.set_xlabel('AE reconstruction R$^2$ per feature (d=16, test split)'); ax.set_ylabel('XGBoost mean |SHAP| (log-odds)')
        fig.tight_layout(); fig.savefig(f'{FIG}/fig_recon_vs_shap.png', dpi=300); plt.close(fig)
log('STAGE4 DONE')
