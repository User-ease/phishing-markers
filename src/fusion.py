"""Combine scores with explicit availability for each specialist."""

import numpy as np
from sklearn.linear_model import LogisticRegression


def fixed_mean(scores):
    scores = np.asarray(scores, dtype=float)
    available = np.isfinite(scores)
    count = available.sum(axis=1)
    total = np.where(available, scores, 0.0).sum(axis=1)
    return np.divide(total, count, out=np.full(len(scores), np.nan), where=count > 0)


class Stacker:
    def __init__(self):
        self.clf = LogisticRegression(max_iter=500, solver="lbfgs")

    def fit(self, scores, y):
        self.clf.fit(self._input(scores), y)
        return self

    def predict(self, scores):
        return self.clf.predict_proba(self._input(scores))[:, 1]

    @staticmethod
    def _input(scores):
        scores = np.asarray(scores, dtype=float)
        available = np.isfinite(scores)
        return np.column_stack((np.where(available, scores, 0.0), available))
