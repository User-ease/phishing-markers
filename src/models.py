"""Модели с единым интерфейсом: fit / predict_proba / save / load.

Каждая модель — тонкая обёртка над sklearn, чтобы train.py и fusion.py
не зависели от того, какая внутри логистическая регрессия или что дальше.
"""

from __future__ import annotations

import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class BaseModel:
    name = "base"

    def fit(self, X, y=None):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def save(self, path):
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path):
        return joblib.load(path)


class FeatureModel(BaseModel):
    """LogReg на табличных признаках (специалист по ссылкам/отправителю)."""

    def __init__(self, seed=0):
        self.name = "features"
        self.seed = seed
        self.cols = None
        self.clf = LogisticRegression(max_iter=3000, random_state=seed)

    def fit(self, X, y):
        import pandas as pd

        self.cols = list(X.columns)
        self.clf.fit(X.values, y)
        return self

    def predict_proba(self, X):
        import pandas as pd

        X = pd.DataFrame(X).reindex(columns=self.cols, fill_value=0)
        return self.clf.predict_proba(X.values)


class TextModel(BaseModel):
    """TF-IDF по маскированному тексту + LogReg (baseline и текстовый специалист)."""

    def __init__(self, seed=0, max_features=50000, min_df=5):
        self.name = "text"
        self.seed = seed
        self.vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=min_df, max_features=max_features
        )
        self.clf = LogisticRegression(max_iter=2000, random_state=seed)

    def fit(self, texts, y):
        self.vec.fit(texts)
        self.clf.fit(self.vec.transform(texts), y)
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))


class GeneralModel(BaseModel):
    """Одна модель снизу: TF-IDF текста + масштабированные табличные признаки."""

    def __init__(self, seed=0, max_features=50000, min_df=5):
        self.name = "general"
        self.seed = seed
        self.vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=min_df, max_features=max_features
        )
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=2000, random_state=seed)
        self.num_cols = None

    def _num(self, num_df):
        import pandas as pd

        num_df = pd.DataFrame(num_df).reindex(columns=self.num_cols, fill_value=0)
        return sparse.csr_matrix(self.scaler.transform(num_df.values))

    def fit(self, texts, num_df, y):
        import pandas as pd

        self.num_cols = list(num_df.columns)
        self.vec.fit(texts)
        num = pd.DataFrame(num_df).reindex(columns=self.num_cols, fill_value=0)
        self.scaler.fit(num.values)
        X = sparse.hstack([self.vec.transform(texts), self._num(num_df)])
        self.clf.fit(X, y)
        return self

    def predict_proba(self, texts, num_df):
        X = sparse.hstack([self.vec.transform(texts), self._num(num_df)])
        return self.clf.predict_proba(X)