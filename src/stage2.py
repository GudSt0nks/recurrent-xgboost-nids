"""Stage 2: XGBoost on [flow features + host context z_t].

z_t is computed from a per-flow score (normally Stage 1's p1; the controls
use shuffled p1 or the true labels). For training rows the score must be
out-of-fold, so Stage 2 is trained only on OOF blocks 2..m.
"""
import pandas as pd

from src import stage1
from src.features import context_features


def stage2_matrix(X_flow, history, score, k):
    ctx = context_features(history, score, k)
    ctx.index = X_flow.index
    return pd.concat([X_flow, ctx], axis=1)


def fit_and_score(X_flow, y, history, score, k, train_rows, eval_rows):
    """Train on train_rows; return the model and scores for each of eval_rows."""
    X = stage2_matrix(X_flow, history, score, k)
    model = stage1.fit(X.iloc[train_rows], y[train_rows])
    return model, {name: stage1.score(model, X.iloc[idx]) for name, idx in eval_rows.items()}
