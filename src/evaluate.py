"""Metrics. Thresholds are always taken from the validation split."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TARGET_FPRS = (0.01, 0.001)


def threshold_at_fpr(scores_val_normal, fpr):
    """Smallest threshold t such that at most `fpr` of validation normals
    have score > t."""
    return np.quantile(scores_val_normal, 1 - fpr, method="higher")


def operating_point(y, s, thr):
    alerts = s > thr
    tp = int((alerts & (y == 1)).sum())
    fp = int((alerts & (y == 0)).sum())
    return {
        "tpr": tp / max(int((y == 1).sum()), 1),
        "fpr": fp / max(int((y == 0).sum()), 1),
        "false_alerts": fp,
        "precision": tp / max(tp + fp, 1),
    }


def evaluate(y_val, s_val, y_test, s_test, test_mask=None):
    """One row of metrics. test_mask optionally restricts the test flows."""
    if test_mask is not None:
        y_test, s_test = y_test[test_mask], s_test[test_mask]
    row = {
        "pr_auc_val": average_precision_score(y_val, s_val),
        "pr_auc": average_precision_score(y_test, s_test),
        "roc_auc": roc_auc_score(y_test, s_test),
    }
    for fpr in TARGET_FPRS:
        thr = threshold_at_fpr(s_val[y_val == 0], fpr)
        tag = f"@{fpr:g}"
        for key, value in operating_point(y_test, s_test, thr).items():
            row[f"{key}{tag}"] = value
    return row


def recall_by_category(y_val, s_val, cats_test, s_test, fpr=0.01):
    thr = threshold_at_fpr(s_val[y_val == 0], fpr)
    alerts = pd.Series(s_test > thr)
    return alerts.groupby(np.asarray(cats_test)).mean()
