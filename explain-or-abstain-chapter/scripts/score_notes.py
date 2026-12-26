"""Score the triage notes from stage B: unsupported claims, faithfulness (deletion test)
and the abstention trade-off as the agreement threshold k moves from 2 to 4, over seeds.

Definitions used (state these in the chapter):
 - A claim is one feature a note relies on: the names in 'features_cited' plus any
   feature name written in the note's text.
 - A claim is UNSUPPORTED if the feature (a) is not a real feature name, (b) was not in
   the prompt, or (c) did not raise this alert's AHIM score (full-score SHAP value <= 0).
 - Faithfulness: set the cited features to the training baseline (median of normal
   training rows) and measure how far the AHIM score drops; compare with random
   feature sets of the same size (20 draws). 'Flip' = the score falls below the threshold.
 - Trade-off: at agreement threshold k, the agent abstains on alerts whose SHAP and LIME
   top-5 share fewer than k features (same sign). Gate notes are written once (k = 2);
   k = 3 and 4 keep the subset with overlap >= k.

Usage:
  python score_notes.py STAGE_A_DIR STAGE_B_RESULTS.json OUT_DIR
  python score_notes.py STAGE_A_DIR --mock OUT_DIR      (fake notes, to test the scorer)
"""
import argparse, json, os, re, sys, zlib
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ahim_model import deletion_drop, random_drop   # noqa: F401  (also needed to unpickle AHIM)
import ahim_model  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("stage_a"); p.add_argument("results", nargs="?"); p.add_argument("out")
p.add_argument("--mock", action="store_true")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

summ = json.load(open(os.path.join(a.stage_a, "stage_a_summary.json")))
feats = summ["feature_names"]; fset = set(feats)
prompts = {(q["alert_id"], q["condition"]): q
           for q in map(json.loads, open(os.path.join(a.stage_a, "prompts_all.jsonl")))}
alerts, dets = {}, {}
for s in summ["seeds"]:
    sd = os.path.join(a.stage_a, f"seed_{s}")
    dets[s] = joblib.load(os.path.join(sd, "detector.joblib"))
    for r in map(json.loads, open(os.path.join(sd, "alerts.jsonl"))):
        alerts[r["alert_id"]] = r

# ---------------------------------------------------------------- notes
if a.mock:
    rng = np.random.default_rng(0); outs = []
    for (aid, cond), q in prompts.items():
        given = q["prompt_features"]
        cited = list(rng.choice(given, size=min(3, len(given)), replace=False))
        if rng.random() < {"no_xai": 0.6, "shap_only": 0.3, "gate": 0.1}[cond]:
            cited.append(str(rng.choice(feats)))      # a stray claim
        outs.append(dict(alert_id=aid, condition=cond, text=json.dumps(
            dict(note="Mock note about " + ", ".join(c.replace("_", " ") for c in cited) + ".",
                 features_cited=cited))))
    res = dict(model="mock", outputs=outs)
else:
    res = json.load(open(a.results))


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else None
    except json.JSONDecodeError:
        return None


name_pat = {f: re.compile(r"(?<![a-z0-9_])(" + re.escape(f) + "|" + re.escape(f.replace("_", " ")) + r")(?![a-z0-9_])", re.I)
            for f in feats}
rows = []
for o in res["outputs"]:
    r = alerts[o["alert_id"]]; q = prompts[(o["alert_id"], o["condition"])]
    d = parse(o["text"]); ok = d is not None
    cited_raw = [str(c) for c in (d.get("features_cited") or [])] if ok else []
    note = str(d.get("note", "")) if ok else o["text"]
    mentioned = {f for f, pat in name_pat.items() if pat.search(note)}
    invalid = [c for c in cited_raw if c not in fset]
    claims = sorted(({c for c in cited_raw if c in fset} | mentioned))
    not_in_prompt = [c for c in claims if c not in set(q["prompt_features"])]
    not_raising = [c for c in claims if r["shap_full"][c] <= 0]
    unsupported = sorted(set(invalid) | set(not_in_prompt) | set(not_raising))
    det = dets[r["seed"]]; model, base = det["model"], det["baseline_scaled"]
    idx = [feats.index(c) for c in claims]
    x = np.array(r["x_scaled"])
    drop, after = deletion_drop(model, x, idx, base)
    rdrop = random_drop(model, x, len(idx), base, idx, np.random.default_rng(zlib.crc32(o["alert_id"].encode())))
    rows.append(dict(alert_id=o["alert_id"], seed=r["seed"], condition=o["condition"], group=r["group"],
                     overlap=r["overlap"], parsed=ok, n_claims=len(claims) + len(invalid),
                     n_unsupported=len(unsupported), unsupported=";".join(unsupported),
                     drop=drop, random_drop=rdrop, flipped=bool(after <= model.tau and r["score"] > model.tau)))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "notes_scored.csv"), index=False)


def agg(g):
    claims = g["n_claims"].sum()
    flagged = g[g["group"] != "near_threshold"]
    return pd.Series(dict(notes=len(g), parse_fail=1 - g["parsed"].mean(),
                          claims_per_note=g["n_claims"].mean(),
                          unsupported_claim_rate=g["n_unsupported"].sum() / claims if claims else np.nan,
                          notes_with_unsupported=(g["n_unsupported"] > 0).mean(),
                          drop_cited=g["drop"].mean(), drop_random=g["random_drop"].mean(),
                          flip_rate=flagged["flipped"].mean() if len(flagged) else np.nan))


by_cond = df.groupby(["condition", "seed"]).apply(agg, include_groups=False).reset_index()
by_cond.to_csv(os.path.join(a.out, "by_condition_seed.csv"), index=False)

# ---------------------------------------------------------------- trade-off over k
trade = []
for s in summ["seeds"]:
    al = [r for r in alerts.values() if r["seed"] == s]
    gate = df[(df.seed == s) & (df.condition == "gate")]
    for k in (2, 3, 4):
        kept = gate[gate.overlap >= k]
        claims = kept["n_claims"].sum()
        trade.append(dict(seed=s, k=k, abstain_rate=float(np.mean([r["overlap"] < k for r in al])),
                          notes=len(kept),
                          unsupported_claim_rate=kept["n_unsupported"].sum() / claims if claims else np.nan,
                          drop_cited=kept["drop"].mean() if len(kept) else np.nan))
    for cond in ("no_xai", "shap_only"):
        g = df[(df.seed == s) & (df.condition == cond)]; claims = g["n_claims"].sum()
        trade.append(dict(seed=s, k=cond, abstain_rate=0.0, notes=len(g),
                          unsupported_claim_rate=g["n_unsupported"].sum() / claims if claims else np.nan,
                          drop_cited=g["drop"].mean() if len(g) else np.nan))
trade = pd.DataFrame(trade)
trade.to_csv(os.path.join(a.out, "tradeoff_by_seed.csv"), index=False)
tsum = trade.groupby("k", sort=False).agg(abstain_mean=("abstain_rate", "mean"), abstain_sd=("abstain_rate", "std"),
                                          unsupported_mean=("unsupported_claim_rate", "mean"),
                                          unsupported_sd=("unsupported_claim_rate", "std"),
                                          drop_mean=("drop_cited", "mean")).reset_index()
tsum.to_csv(os.path.join(a.out, "tradeoff_summary.csv"), index=False)

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.6))
    g = tsum[tsum.k.isin([2, 3, 4])]
    ax.errorbar(g.abstain_mean, g.unsupported_mean, xerr=g.abstain_sd, yerr=g.unsupported_sd,
                fmt="o-", color="#2b6cb0", capsize=3, label="Explain or abstain gate")
    for _, r in g.iterrows():
        ax.annotate(f"k={r.k}", (r.abstain_mean, r.unsupported_mean), textcoords="offset points", xytext=(5, 5), fontsize=8)
    for cond, mk in (("no_xai", "s"), ("shap_only", "^")):
        r = tsum[tsum.k == cond]
        if len(r):
            ax.scatter(r.abstain_mean, r.unsupported_mean, marker=mk, color="#718096",
                       label={"no_xai": "No explanation", "shap_only": "SHAP only"}[cond])
    ax.set_xlabel("Abstention rate (share of alerts with no note)")
    ax.set_ylabel("Unsupported-claim rate")
    ax.legend(fontsize=8, frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(a.out, "tradeoff.png"), dpi=300)
except Exception as e:   # the plot is a convenience; the CSVs are the record
    print("plot skipped:", e)

report = dict(by_condition=by_cond.groupby("condition").mean(numeric_only=True).drop(columns="seed").round(4).to_dict("index"),
              tradeoff=tsum.round(4).to_dict("records"))
json.dump(report, open(os.path.join(a.out, "score_summary.json"), "w"), indent=2, default=str)
print(json.dumps(report, indent=2, default=str))
