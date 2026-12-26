"""Shared setup for the IEEE Access rerun (seed 42).
Data: Final_ITD.csv (29,880 x 37 + target). Verified on 2026-11-01 to be exactly
insider_threat_dataset.csv (299,880 rows) -> identifiers dropped -> majority class
randomly undersampled with random_state=42 -> z-score standardised (35 of 37 columns
matched row-for-row; the two time columns need imputation that is not documented).
"""
import os, sys
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['PYTHONHASHSEED'] = '42'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import json, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

SEED = 42
BASE = os.environ.get('ITD_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = f'{BASE}/results'
os.makedirs(RES, exist_ok=True)
os.makedirs(f'{RES}/figures', exist_ok=True)
os.makedirs(f'{RES}/models', exist_ok=True)
TARGET = 'is_emp_malicious'


def load():
    df = pd.read_csv(f'{BASE}/data/Final_ITD.csv')
    X = df.drop(columns=[TARGET]); y = df[TARGET].values
    return X.values.astype('float64'), y, list(X.columns)


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def folds(X, y):
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))


def metrics(y_true, y_pred, y_prob):
    return dict(accuracy=accuracy_score(y_true, y_pred),
                precision=precision_score(y_true, y_pred, zero_division=0),
                recall=recall_score(y_true, y_pred, zero_division=0),
                f1=f1_score(y_true, y_pred, zero_division=0),
                roc_auc=roc_auc_score(y_true, y_prob))


def cm(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return dict(TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))


# ---- models: hyperparameters = grid-search winners recorded in the baseline notebook
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RF_PARAMS = dict(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=1,
                 max_features='sqrt', random_state=SEED, n_jobs=2)
XGB_PARAMS = dict(objective='binary:logistic', eval_metric='logloss', n_estimators=300,
                  max_depth=7, learning_rate=0.2, subsample=0.8, colsample_bytree=1.0,
                  gamma=0, random_state=SEED, n_jobs=2)


def build_rf():
    return RandomForestClassifier(**RF_PARAMS)


def build_xgb():
    return XGBClassifier(**XGB_PARAMS)


def build_mlp():
    return Pipeline([('scaler', StandardScaler()),
                     ('mlp', MLPClassifier(hidden_layer_sizes=(128,), activation='relu',
                                           solver='adam', alpha=0.0001,
                                           learning_rate='constant', max_iter=500,
                                           random_state=SEED))])


class AEMLP:
    """Keras AE-MLP as in the baseline notebook: AE 37-32-d-32-37 (linear out),
    MSE, Adam 1e-3, 50 epochs, batch 32, val 0.1; then MLP d-32-16-1 on codes, BCE,
    50 epochs, batch 32, val 0.1. d=None -> no autoencoder (MLP head on 37 inputs)."""

    def __init__(self, d=16):
        self.d = d

    def fit(self, X, y):
        import tensorflow as tf
        from tensorflow.keras import layers, Model, Sequential
        tf.keras.utils.set_random_seed(SEED)
        tf.config.experimental.enable_op_determinism()
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        n = Xs.shape[1]
        if self.d is not None:
            inp = layers.Input(shape=(n,))
            e = layers.Dense(32, activation='relu')(inp)
            e = layers.Dense(self.d, activation='relu')(e)
            dd = layers.Dense(32, activation='relu')(e)
            out = layers.Dense(n, activation='linear')(dd)
            self.ae = Model(inp, out); self.encoder = Model(inp, e)
            self.ae.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='mse')
            h = self.ae.fit(Xs, Xs, epochs=50, batch_size=32, validation_split=0.1, verbose=0)
            self.ae_loss = float(h.history['loss'][-1]); self.ae_val_loss = float(h.history['val_loss'][-1])
            Z = self.encoder.predict(Xs, verbose=0, batch_size=4096)
            k = self.d
        else:
            Z = Xs; k = n
        self.mlp = Sequential([layers.Input(shape=(k,)), layers.Dense(32, activation='relu'),
                               layers.Dense(16, activation='relu'), layers.Dense(1, activation='sigmoid')])
        self.mlp.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='binary_crossentropy')
        self.mlp.fit(Z, y, epochs=50, batch_size=32, validation_split=0.1, verbose=0)
        return self

    def encode(self, X):
        Xs = self.scaler.transform(X)
        return Xs if self.d is None else self.encoder.predict(Xs, verbose=0, batch_size=4096)

    def reconstruct(self, X):
        return self.ae.predict(self.scaler.transform(X), verbose=0, batch_size=4096)

    def predict_proba(self, X):
        p = self.mlp.predict(self.encode(np.asarray(X, dtype='float64')), verbose=0, batch_size=4096).ravel()
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def save_json(obj, name):
    with open(f'{RES}/{name}', 'w') as f:
        json.dump(obj, f, indent=2, default=float)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
