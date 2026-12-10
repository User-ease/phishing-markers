"""Сравнение способов объединения специалистов.

Специалисты предсказывают вероятности класса 1; мы сравниваем:
- одну общую модель (в models.GeneralModel);
- сумму с постоянными весами;
- сумму с обучаемыми весами (stacking на валидации).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


def fixed_sum(probas, weights=None):
    """Среднее вероятностей (постоянные веса)."""
    probas = [np.asarray(p) for p in probas]
    if weights is None:
        weights = [1.0 / len(probas)] * len(probas)
    total = np.zeros_like(probas[0])
    for p, w in zip(probas, weights):
        total += w * p
    return total


class Stacker:
    """Обучаемые веса: LogReg поверх вероятностей специалистов."""

    def __init__(self, seed=0):
        self.seed = seed
        self.clf = LogisticRegression(max_iter=1000, random_state=seed)

    def fit(self, probas, y):
        X = np.column_stack([np.asarray(p) for p in probas])
        self.clf.fit(X, y)
        return self

    def predict(self, probas):
        X = np.column_stack([np.asarray(p) for p in probas])
        return self.clf.predict_proba(X)[:, 1]