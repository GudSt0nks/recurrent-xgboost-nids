"""Stage 1: one global XGBoost on per-flow features.

Also produces out-of-fold (OOF) scores for the training split with
forward-chained blocks: train is cut into m blocks in time order; block j is
scored by a model trained on blocks 1..j-1. Block 1 gets no score (NaN).
"""
import numpy as np
import xgboost as xgb

# Fixed, not tuned. Any change must be chosen on validation and logged.
XGB_PARAMS = dict(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    tree_method="hist", enable_categorical=True,
    n_jobs=-1, random_state=0,
)


def make_model():
    return xgb.XGBClassifier(**XGB_PARAMS)


def fit(X, y):
    return make_model().fit(X, y)


def score(model, X):
    return model.predict_proba(X)[:, 1]


def oof_scores(X_train, y_train, m):
    """Forward-chained OOF scores for the (time-ordered) training rows."""
    blocks = np.array_split(np.arange(len(X_train)), m)
    out = np.full(len(X_train), np.nan)
    for j in range(1, m):
        past = np.concatenate(blocks[:j])
        model = fit(X_train.iloc[past], y_train[past])
        out[blocks[j]] = score(model, X_train.iloc[blocks[j]])
        print(f"  OOF block {j + 1}/{m}: trained on {len(past):,} flows")
    return out, blocks
