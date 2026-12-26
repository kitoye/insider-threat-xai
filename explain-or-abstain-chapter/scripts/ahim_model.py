"""Shared pieces for the explain-or-abstain pipeline: the preprocessor, the AHIM-XGB
detector and the deletion (faithfulness) test. Imported by stage_a_ahim.py and
score_notes.py, so a saved detector can be reloaded by the scorer."""
import numpy as np
import pandas as pd

# Columns the earlier version of this pipeline drops before training.
DROP_COLUMNS = ["employee_id", "date", "first_entry_time", "last_exit_time",
                "country_name", "trip_day_number", "is_malicious", "is_emp_malicious"]


class Preprocessor:
    """Label-encode categoricals, impute medians and min-max scale, all fitted on
    training rows only (the earlier version fitted the scaler on the whole file)."""

    def fit(self, df):
        self.cols = list(df.columns)
        self.cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        self.num_cols = [c for c in self.cols if c not in self.cat_cols]
        self.maps = {c: {v: i for i, v in enumerate(sorted(df[c].fillna("Unknown").astype(str).unique()))}
                     for c in self.cat_cols}
        self.medians = df[self.num_cols].median()
        X = self._encode(df)
        self.lo, self.hi = X.min(axis=0), X.max(axis=0)
        return self

    def _encode(self, df):
        out = pd.DataFrame(index=df.index)
        for c in self.cols:
            if c in self.cat_cols:
                m = self.maps[c]
                out[c] = df[c].fillna("Unknown").astype(str).map(m).fillna(len(m)).astype(float)
            else:
                out[c] = df[c].fillna(self.medians[c]).astype(float)
        return out.values

    def transform(self, df):
        X = self._encode(df)
        rng = np.where(self.hi - self.lo == 0, 1.0, self.hi - self.lo)
        return (X - self.lo) / rng


class AHIM:
    """S(x) = alpha * s_IF(x) + (1 - alpha) * p_XGB(x).
    s_IF uses the TRAINING min/max of the Isolation Forest decision function, clipped
    to [0, 1], so validation and test scores sit on the training scale."""

    def __init__(self, if_model, xgb_model, X_train):
        self.if_model, self.xgb_model = if_model, xgb_model
        d = if_model.decision_function(X_train)
        self.d_min, self.d_max = float(d.min()), float(d.max())
        self.alpha, self.tau = 0.5, 0.5

    def s_if(self, X):
        d = self.if_model.decision_function(np.atleast_2d(X))
        return np.clip((self.d_max - d) / (self.d_max - self.d_min), 0.0, 1.0)

    def p_xgb(self, X):
        return self.xgb_model.predict_proba(np.atleast_2d(X))[:, 1]

    def score(self, X):
        X = np.atleast_2d(X)
        return self.alpha * self.s_if(X) + (1 - self.alpha) * self.p_xgb(X)


def tune_alpha_tau(s_if, p_xgb, y):
    """Grid search for alpha and the decision threshold that maximise F1 (run on validation)."""
    best = (-1.0, 0.5, 0.5)
    for a in np.round(np.arange(0.01, 1.0, 0.02), 2):
        s = a * s_if + (1 - a) * p_xgb
        for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
            pred = s > t
            tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best[0]:
                best = (f1, float(a), float(t))
    return best


def deletion_drop(model, x, idx, baseline):
    """Score drop when the features in idx are set to the training baseline
    (median of normal training rows). Positive = the cited features carried the score."""
    x = np.asarray(x, float)
    x2 = x.copy()
    if len(idx):
        x2[list(idx)] = baseline[list(idx)]
    s0, s1 = model.score(np.vstack([x, x2]))
    return float(s0 - s1), float(s1)


def random_drop(model, x, size, baseline, exclude, rng, draws=20):
    """Mean drop for random feature sets of the same size (the control)."""
    pool = np.setdiff1d(np.arange(len(x)), list(exclude))
    if size == 0 or len(pool) < size:
        return 0.0
    rows = [np.asarray(x, float)]
    for _ in range(draws):
        x2 = np.asarray(x, float).copy()
        pick = rng.choice(pool, size=size, replace=False)
        x2[pick] = baseline[pick]
        rows.append(x2)
    s = model.score(np.vstack(rows))
    return float(np.mean(s[0] - s[1:]))
