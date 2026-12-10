"""Метрики и разбивка по источникам."""

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


def metrics(y_true, proba):
    """proba — вероятность класса 1."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    out = {"n": int(len(y_true))}
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = round(float(roc_auc_score(y_true, proba)), 4)
        out["pr_auc"] = round(float(average_precision_score(y_true, proba)), 4)
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    out["acc"] = round(float(accuracy_score(y_true, (proba >= 0.5).astype(int))), 4)
    return out


def by_source(y, src, proba):
    """Метрики по каждому источнику отдельно (для переноса между источниками)."""
    y = np.asarray(y)
    src = np.asarray(src)
    proba = np.asarray(proba)
    out = {}
    for s in sorted(set(src.tolist())):
        mask = src == s
        out[s] = metrics(y[mask], proba[mask])
    return out