"""Stage A (CPU): AHIM-XGB detector, SHAP and LIME on the FULL AHIM score, the
explain-or-abstain gate, and the prompts for the language model (stage B).

What changed from the earlier version of this pipeline:
 1. Train / validation / test are split BY EMPLOYEE (60/20/20 of employees,
    stratified on whether the employee ever has a malicious day). No employee's
    days appear in two sets. --split row reproduces the old row split for comparison.
 2. Encoders, imputation and min-max scaling are fitted on training rows only.
 3. Isolation Forest scores use the training min/max (clipped), not test-only scaling.
 4. alpha and the threshold are tuned on the validation employees, not on training.
 5. SHAP (permutation, interventional, 100-row background) and LIME (regression mode)
    explain the full score S = alpha*s_IF + (1-alpha)*p_XGB, so the gate covers the
    Isolation Forest half too. TreeSHAP on the XGBoost half alone is kept for comparison.
 6. Everything the scorer needs for the deletion (faithfulness) test is saved.
 7. Several seeds: each seed re-splits employees, retrains, and reruns SHAP and LIME.

Usage:
  python stage_a_ahim.py DATA.csv OUT_DIR [--seeds 0 1 2] [--split employee|row]
                         [--n-tp 100 --n-fp 50 --n-near 50] [--k-top 5]
Outputs: OUT_DIR/seed_<s>/{alerts.jsonl, detector.joblib, summary.json},
         OUT_DIR/prompts_all.jsonl and OUT_DIR/stage_a_summary.json
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ahim_model import DROP_COLUMNS, Preprocessor, AHIM, tune_alpha_tau, deletion_drop, random_drop

TARGET = "is_malicious"

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("out")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--split", choices=["employee", "row"], default="employee")
p.add_argument("--n-tp", type=int, default=100); p.add_argument("--n-fp", type=int, default=50)
p.add_argument("--n-near", type=int, default=50)
p.add_argument("--k-top", type=int, default=5, help="top-k features taken from SHAP and from LIME")
p.add_argument("--lime-samples", type=int, default=5000)
p.add_argument("--shap-perms", type=int, default=10, help="permutations per alert for SHAP")
p.add_argument("--no-row-check", action="store_true", help="skip the 299,880-row check (for test data)")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

import shap, xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix)

# ---------------------------------------------------------------- data
df = pd.read_csv(a.data)
df.columns = df.columns.str.strip()
df = df.dropna(subset=["employee_id"]).reset_index(drop=True)   # raw file has 2 summary rows
df[TARGET] = df[TARGET].astype(int)
if not a.no_row_check and len(df) != 299880:
    print(f"WARNING: expected 299,880 rows, got {len(df):,}; check the file before using these results", flush=True)
print(f"data: {len(df):,} rows, {df.shape[1]} columns, {df[TARGET].mean()*100:.2f}% malicious, "
      f"{df['employee_id'].nunique():,} employees", flush=True)
y_all = df[TARGET].values
emp = df["employee_id"].values
raw = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
feats = list(raw.columns)
M = len(feats)


def split(seed):
    if a.split == "row":
        idx = np.arange(len(df))
        tr, te = train_test_split(idx, test_size=0.2, stratify=y_all, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.25, stratify=y_all[tr], random_state=seed)
        return tr, va, te
    lab = df.groupby("employee_id")[TARGET].max()
    e = lab.index.values
    e_tr, e_te = train_test_split(e, test_size=0.2, stratify=lab.values, random_state=seed)
    e_tr, e_va = train_test_split(e_tr, test_size=0.25, stratify=lab.loc[e_tr].values, random_state=seed)
    sets = [np.where(np.isin(emp, s))[0] for s in (e_tr, e_va, e_te)]
    assert not (set(emp[sets[0]]) & set(emp[sets[2]])) and not (set(emp[sets[1]]) & set(emp[sets[2]]))
    return sets


def metrics(y, score, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return dict(precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred)), f1=float(f1_score(y, pred)),
                fpr=float(cm[0, 1] / max(1, cm[0].sum())), auc=float(roc_auc_score(y, score)),
                pr_auc=float(average_precision_score(y, score)), tn=int(cm[0, 0]), fp=int(cm[0, 1]),
                fn=int(cm[1, 0]), tp=int(cm[1, 1]))


def typical(rows):
    """Typical value of a normal employee, in the units the analyst sees."""
    out = {}
    for c in feats:
        s = rows[c]
        if pd.api.types.is_numeric_dtype(s):
            out[c] = float(s.median())
        else:
            m = s.dropna().astype(str).mode()
            out[c] = str(m.iloc[0]) if len(m) else "Unknown"
    return out


def show(v):
    return f"{v:g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


SYS = ("You are a security analyst's assistant. Write a short triage note (under 120 words) "
       "explaining the insider-threat detector's risk score for this employee-day. Use only the "
       "features listed and do not add facts that are not given. Return only JSON with keys "
       "'note' and 'features_cited' (the exact feature names you relied on).")

all_prompts, seed_summaries = [], []
for seed in a.seeds:
    t_seed = time.time()
    sd = os.path.join(a.out, f"seed_{seed}"); os.makedirs(sd, exist_ok=True)
    rng = np.random.default_rng(seed)
    tr, va, te = split(seed)
    pre = Preprocessor().fit(raw.iloc[tr])
    Xtr, Xva, Xte = (pre.transform(raw.iloc[i]) for i in (tr, va, te))
    ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
    print(f"\n[seed {seed}] split={a.split}: train {len(tr):,} / val {len(va):,} / test {len(te):,} rows; "
          f"test malicious {yte.sum():,}", flush=True)

    # ------------------------------------------------------------ detector
    if_model = IsolationForest(n_estimators=200, contamination=0.025, random_state=seed, n_jobs=-1).fit(Xtr)
    spw = (len(ytr) - ytr.sum()) / max(1, ytr.sum())
    xgb_model = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, scale_pos_weight=spw,
                                  eval_metric="logloss", random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    model = AHIM(if_model, xgb_model, Xtr)
    f1v, model.alpha, model.tau = tune_alpha_tau(model.s_if(Xva), model.p_xgb(Xva), yva)
    s_te = model.score(Xte); pred = (s_te > model.tau).astype(int)
    det = dict(alpha=model.alpha, tau=model.tau, val_f1=f1v,
               AHIM=metrics(yte, s_te, pred),
               XGB=metrics(yte, model.p_xgb(Xte), (model.p_xgb(Xte) >= 0.5).astype(int)),
               IF=metrics(yte, model.s_if(Xte), (if_model.predict(Xte) == -1).astype(int)))
    print(f"  alpha={model.alpha:.2f} tau={model.tau:.2f}  AHIM test F1={det['AHIM']['f1']:.3f} "
          f"AUC={det['AHIM']['auc']:.3f} PR-AUC={det['AHIM']['pr_auc']:.3f}  "
          f"XGB F1={det['XGB']['f1']:.3f}  IF F1={det['IF']['f1']:.3f}", flush=True)

    # ------------------------------------------------------------ alert sample
    idx = np.arange(len(yte))
    tp = idx[(pred == 1) & (yte == 1)]; fp = idx[(pred == 1) & (yte == 0)]
    near = idx[np.abs(s_te - model.tau) < 0.1]
    def take(pool, n, used):
        pool = np.setdiff1d(pool, used)
        return rng.choice(pool, size=min(n, len(pool)), replace=False) if len(pool) else np.array([], int)
    s_tp = take(tp, a.n_tp, []); s_fp = take(fp, a.n_fp, s_tp); s_near = take(near, a.n_near, np.r_[s_tp, s_fp])
    sample = ([(int(i), "true_alert") for i in s_tp] + [(int(i), "false_alarm") for i in s_fp]
              + [(int(i), "near_threshold") for i in s_near])
    print(f"  alerts: {len(s_tp)} true, {len(s_fp)} false alarms, {len(s_near)} near the threshold", flush=True)

    # ------------------------------------------------------------ explainers
    normal_tr = ytr == 0
    base_scaled = np.median(Xtr[normal_tr], axis=0)              # deletion baseline
    base_raw = typical(raw.iloc[tr][normal_tr])                  # shown to the model
    bg = Xtr[rng.choice(len(Xtr), size=min(100, len(Xtr)), replace=False)]
    shap_full = shap.PermutationExplainer(model.score, shap.maskers.Independent(bg, max_samples=100), seed=seed)
    shap_xgb = shap.TreeExplainer(xgb_model, data=bg, model_output="probability",
                                  feature_perturbation="interventional")
    lime_bg = Xtr[rng.choice(len(Xtr), size=min(20000, len(Xtr)), replace=False)]
    lime_exp = LimeTabularExplainer(lime_bg, feature_names=feats, mode="regression",
                                    discretize_continuous=True, random_state=seed)
    K = a.k_top
    rows = []; t0 = time.time()
    Xs = Xte[[i for i, _ in sample]] if sample else np.zeros((0, M))
    phi_all = shap_full(Xs, max_evals=2 * M * a.shap_perms + 1, silent=True).values if len(Xs) else []
    phi_x_all = shap_xgb.shap_values(Xs) if len(Xs) else []
    for n, (i, group) in enumerate(sample):
        x = Xte[i]; phi = phi_all[n]; phi_x = phi_x_all[n]
        s_order = np.argsort(-np.abs(phi))[:K]
        le = lime_exp.explain_instance(x, model.score, num_features=K, num_samples=a.lime_samples)
        lw = dict(le.as_map()[1])   # in regression mode LIME stores a sign-flipped copy under key 0
        l_order = [j for j, _ in sorted(lw.items(), key=lambda t: -abs(t[1]))][:K]
        # agreement: in both top-k lists AND pushing the score the same way
        shared = [int(j) for j in s_order if j in lw and np.sign(lw[j]) == np.sign(phi[j]) and phi[j] != 0]
        xgb_top = list(np.argsort(-np.abs(phi_x))[:K])
        rid = f"s{seed}_{i}"
        sh_drop, _ = deletion_drop(model, x, shared, base_scaled)
        r_drop = random_drop(model, x, len(shared), base_scaled, shared, rng)
        rv = raw.iloc[te[i]]
        rows.append(dict(alert_id=rid, seed=seed, test_row=i, employee_id=str(emp[te[i]]), group=group,
                         label=int(yte[i]), score=float(s_te[i]), tau=model.tau,
                         shap_top=[feats[j] for j in s_order], lime_top=[feats[j] for j in l_order],
                         shared=[feats[j] for j in shared], overlap=len(shared),
                         shap_full={feats[j]: float(phi[j]) for j in range(M)},
                         lime={feats[j]: float(w) for j, w in lw.items()},
                         xgb_only_top=[feats[j] for j in xgb_top],
                         full_vs_xgb_overlap=len(set(s_order) & set(xgb_top)),
                         consensus_drop=sh_drop, consensus_random_drop=r_drop,
                         x_scaled=[float(v) for v in x],
                         values={c: (float(rv[c]) if pd.api.types.is_numeric_dtype(raw[c]) and pd.notna(rv[c]) else str(rv[c])) for c in feats},
                         typical=base_raw))
        if (n + 1) % 50 == 0:
            print(f"  explained {n+1}/{len(sample)} in {time.time()-t0:.0f}s", flush=True)
    print(f"  explanations done in {time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------------------ prompts
    def lines(r, names, direction=False):
        out = []
        for f in names:
            d = ""
            if direction:
                d = " (raised the risk score)" if r["shap_full"][f] > 0 else " (lowered the risk score)"
            out.append(f"- {f}: {show(r['values'][f])} (typical normal employee: {show(r['typical'][f])}){d}")
        return "\n".join(out)
    for r in rows:
        head = f"Detector risk score: {r['score']:.2f} (alert threshold {model.tau:.2f}).\n"
        base = dict(alert_id=r["alert_id"], seed=seed, system=SYS)
        all_prompts.append(dict(base, condition="no_xai", prompt_features=feats,
                                user=head + "All recorded features:\n" + lines(r, feats)))
        all_prompts.append(dict(base, condition="shap_only", prompt_features=r["shap_top"],
                                user=head + "Features the detector relied on most:\n" + lines(r, r["shap_top"], True)))
        if r["overlap"] >= 2:   # the gate at k = 2; k = 3 and 4 are subsets, applied in scoring
            all_prompts.append(dict(base, condition="gate", prompt_features=r["shared"],
                                    user=head + "Features two independent explanation methods agree on:\n"
                                    + lines(r, r["shared"], True)))

    joblib.dump(dict(model=model, preprocessor=pre, feature_names=feats, baseline_scaled=base_scaled),
                os.path.join(sd, "detector.joblib"))
    with open(os.path.join(sd, "alerts.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    ov = np.array([r["overlap"] for r in rows]) if rows else np.array([])
    cons = [r for r in rows if r["overlap"] >= 2]
    summ = dict(seed=seed, split=a.split, detector=det, n_alerts=len(rows),
                n_employees=dict(train=int(len(set(emp[tr]))), val=int(len(set(emp[va]))), test=int(len(set(emp[te])))),
                overlap_hist={int(k): int((ov == k).sum()) for k in range(K + 1)},
                abstain_rate={f"k={k}": float((ov < k).mean()) if len(ov) else None for k in (2, 3, 4)},
                full_vs_xgb_top_overlap_mean=float(np.mean([r["full_vs_xgb_overlap"] for r in rows])) if rows else None,
                consensus_drop_mean=float(np.mean([r["consensus_drop"] for r in cons])) if cons else None,
                consensus_random_drop_mean=float(np.mean([r["consensus_random_drop"] for r in cons])) if cons else None,
                seconds=round(time.time() - t_seed, 1))
    json.dump(summ, open(os.path.join(sd, "summary.json"), "w"), indent=2)
    seed_summaries.append(summ)
    print(f"  overlap {summ['overlap_hist']}  abstain {summ['abstain_rate']}", flush=True)

with open(os.path.join(a.out, "prompts_all.jsonl"), "w") as f:
    for q in all_prompts: f.write(json.dumps(q) + "\n")
json.dump(dict(feature_names=feats, n_features=M, seeds=a.seeds, split=a.split, k_top=a.k_top,
               n_prompts=len(all_prompts), per_seed=seed_summaries),
          open(os.path.join(a.out, "stage_a_summary.json"), "w"), indent=2)
print(f"\nwrote {len(all_prompts)} prompts for {len(a.seeds)} seeds to {a.out}", flush=True)
