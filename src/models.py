"""Classical baselines and reusable feature-family selectors."""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .fusion import Stacker, fixed_mean


def vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30_000, sublinear_tf=True)


def numeric_table(frame, drop=()):
    return frame.loc[:, [
        col for col in frame if col.startswith(("url_", "snd_")) and
        not any(col.startswith(prefix) for prefix in drop)
    ]]


class FeatureModel:
    """Train only where the selected feature family is present."""

    def __init__(self, prefix, availability):
        self.prefix = prefix
        self.availability = availability
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=500, solver="lbfgs")
        self.fitted = False

    def _input(self, frame):
        return frame.loc[frame[self.availability], frame.columns.str.startswith(self.prefix)]

    def fit(self, frame):
        y = frame.loc[frame[self.availability], "label"]
        if y.nunique() == 2:
            self.clf.fit(self.scaler.fit_transform(self._input(frame)), y)
            self.fitted = True
        return self

    def predict(self, frame):
        scores = np.full(len(frame), np.nan)
        if self.fitted and frame[self.availability].any():
            scores[frame[self.availability].to_numpy()] = self.clf.predict_proba(
                self.scaler.transform(self._input(frame))
            )[:, 1]
        return scores


class TextModel:
    def __init__(self):
        self.vec = vectorizer()
        self.clf = LogisticRegression(max_iter=500, solver="lbfgs")

    def fit(self, texts, y):
        self.clf.fit(self.vec.fit_transform(texts), y)
        return self

    def predict(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))[:, 1]


class GeneralModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=500, solver="lbfgs")

    def fit(self, text_features, numbers, y):
        numbers = self.scaler.fit_transform(numbers)
        self.clf.fit(self._combine(text_features, numbers), y)
        return self

    def predict(self, text_features, numbers):
        numbers = self.scaler.transform(numbers)
        return self.clf.predict_proba(self._combine(text_features, numbers))[:, 1]

    @staticmethod
    def _combine(text_features, numbers):
        return sparse.hstack((text_features, sparse.csr_matrix(numbers)), format="csr")


BASELINE = ("text", "links", "sender", "general", "fixed_mean", "stacked")
ABLATIONS = {"general_without_links": ("url_",), "general_without_sender": ("snd_",)}


class ClassicalStudy:
    """Fit the three specialists and the fusion methods with disjoint roles."""

    def __init__(self, train, blend, ablations=False):
        self.text = TextModel().fit(train["text_masked"], train["label"])
        self.links = FeatureModel("url_", "has_links").fit(train)
        self.sender = FeatureModel("snd_", "has_sender").fit(train)
        train_text = self.encode(train)
        self.general = GeneralModel().fit(train_text, numeric_table(train), train["label"])
        self.ablations = {
            name: GeneralModel().fit(train_text, numeric_table(train, drop), train["label"])
            for name, drop in ABLATIONS.items() if ablations
        }
        self.stacker = Stacker().fit(self.experts(blend, self.encode(blend)), blend["label"])

    def encode(self, frame):
        return self.text.vec.transform(frame["text_masked"])

    def experts(self, frame, encoded):
        return np.column_stack((self.text.clf.predict_proba(encoded)[:, 1],
                                self.links.predict(frame), self.sender.predict(frame)))

    def predict(self, frame, encoded=None, include_ablations=False):
        if encoded is None:
            encoded = self.encode(frame)
        experts = self.experts(frame, encoded)
        scores = {name: experts[:, index] for index, name in enumerate(BASELINE[:3])}
        scores.update(general=self.general.predict(encoded, numeric_table(frame)),
                      fixed_mean=fixed_mean(experts), stacked=self.stacker.predict(experts))
        if include_ablations:
            for name, model in self.ablations.items():
                scores[name] = model.predict(encoded, numeric_table(frame, ABLATIONS[name]))
        return scores
