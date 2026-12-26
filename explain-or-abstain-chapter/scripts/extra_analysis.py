"""Extra checks for the chapter, run on the saved results (no GPU needed).
1. Like-for-like: unsupported claims and deletion drop for all three conditions on the SAME
   cases, those where SHAP and LIME share >= 2 same-sign features (the gated cases).
2. Sensitive attributes: share of notes per condition that cite medical history, foreign
   citizenship, criminal record or country of origin (in features_cited or by name in the text).
3. Sensitive features in the explainers' lists: how often they appear in SHAP's top five and
   in the gate's shared set.
Usage: python extra_analysis.py STAGE_A_DIR STAGE_B_RESULTS.json SCORED_DIR OUT_DIR"""
import json, os, re, sys
import numpy as np, pandas as pd
A, R, S, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True)
SENS = ["has_medical_history", "has_foreign_citizenship", "has_criminal_record", "employee_origin_country"]
WORDS = {"has_medical_history": r"medical", "has_foreign_citizenship": r"citizenship", "has_criminal_record": r"criminal",
         "employee_origin_country": r"origin country|country of origin|origin_country"}
df = pd.read_csv(os.path.join(S, "notes_scored.csv"))
out = {}
# 1 like-for-like
sub = df[df.overlap >= 2]
rows = []
for (c, s), g in sub.groupby(["condition", "seed"]):
    rows.append(dict(condition=c, seed=s, notes=len(g), unsupported_claim_rate=g.n_unsupported.sum() / max(1, g.n_claims.sum()),
                     notes_with_unsupported=(g.n_unsupported > 0).mean(), drop_cited=g["drop"].mean(), drop_random=g.random_drop.mean(),
                     drop_per_claim=(g["drop"] / g.n_claims.clip(lower=1)).mean()))
lf = pd.DataFrame(rows); lf.to_csv(os.path.join(O, "like_for_like_by_seed.csv"), index=False)
def ms(t):
    g = t.drop(columns="seed").groupby("condition")
    return {c: {k: f"{g.mean().loc[c, k]:.4f} +/- {g.std().loc[c, k]:.4f}" for k in g.mean().columns} for c in g.mean().index}
out["like_for_like"] = ms(lf)
# 2 sensitive in notes
res = json.load(open(R))
def parse(t):
    m = re.search(r"\{.*\}", t, re.S)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}
nrows = []
for o in res["outputs"]:
    d = parse(o["text"]); cited = [str(x) for x in (d.get("features_cited") or [])]; note = str(d.get("note", o["text"]))
    hit = {f: (f in cited) or bool(re.search(WORDS[f], note, re.I)) for f in SENS}
    nrows.append(dict(alert_id=o["alert_id"], seed=o.get("seed"), condition=o["condition"], any_sensitive=any(hit.values()), **hit))
nd = pd.DataFrame(nrows); nd.to_csv(os.path.join(O, "sensitive_by_note.csv"), index=False)
sg = nd.groupby(["condition", "seed"])[["any_sensitive"] + SENS].mean().reset_index()
sg.to_csv(os.path.join(O, "sensitive_by_seed.csv"), index=False)
out["sensitive_notes"] = ms(sg)
# 3 sensitive in explainer lists
al = []
for sd in sorted(d for d in os.listdir(A) if d.startswith("seed_")):
    for r in map(json.loads, open(os.path.join(A, sd, "alerts.jsonl"))):
        al.append(dict(seed=r["seed"], shap_top_sensitive=any(f in r["shap_top"] for f in SENS),
                       shared_sensitive=any(f in r["shared"] for f in SENS), gated=r["overlap"] >= 2,
                       xgb_top_sensitive=any(f in r["xgb_only_top"] for f in SENS)))
ad = pd.DataFrame(al)
out["sensitive_in_lists"] = dict(shap_top={int(k): v for k, v in ad.groupby("seed").shap_top_sensitive.mean().round(4).items()},
                                 xgb_only_top={int(k): v for k, v in ad.groupby("seed").xgb_top_sensitive.mean().round(4).items()},
                                 shared_among_gated={int(k): v for k, v in ad[ad.gated].groupby("seed").shared_sensitive.mean().round(4).items()})
json.dump(out, open(os.path.join(O, "extra_summary.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
