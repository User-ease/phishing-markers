"""Metrics and validation-only operating points for binary email scores."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def validation_threshold(y_true, proba):
    """Maximize validation F1, preferring the highest threshold among ties."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    keep = np.isfinite(proba)
    if len(np.unique(y_true[keep])) != 2:
        return None
    precision, recall, thresholds = precision_recall_curve(y_true[keep], proba[keep])
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(thresholds[np.flatnonzero(scores == scores.max())[-1]])


def metrics(y_true, proba, threshold=0.5):
    y_true = np.asarray(y_true, dtype=bool)
    proba = np.asarray(proba, dtype=float)
    scored = np.isfinite(proba)
    y = y_true[scored]
    p = proba[scored]

    out = dict(
        n=len(y_true), scored=len(y), positives=int(y.sum()), coverage=round(scored.mean(), 6)
        if len(scored) else None,
        roc_auc=None, average_precision=None, threshold=threshold,
        accuracy=None, precision=None, recall=None, f1=None, fpr=None,
        tp=None, fp=None, tn=None, fn=None,
    )
    if len(np.unique(y)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y, p)), 6)
        out["average_precision"] = round(float(average_precision_score(y, p)), 6)
    if not len(y) or threshold is None:
        return out

    pred = p >= threshold
    tp = int(np.count_nonzero(pred & y))
    fp = int(np.count_nonzero(pred & ~y))
    tn = int(np.count_nonzero(~pred & ~y))
    fn = int(np.count_nonzero(~pred & y))
    out.update(
        tp=tp, fp=fp, tn=tn, fn=fn, accuracy=round((tp + tn) / len(y), 6),
        precision=round(tp / (tp + fp), 6) if tp + fp else None,
        recall=round(tp / (tp + fn), 6) if tp + fn else None,
        f1=round(2 * tp / (2 * tp + fp + fn), 6) if tp + fn else None,
        fpr=round(fp / (fp + tn), 6) if fp + tn else None,
    )
    return out
