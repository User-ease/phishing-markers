"""Робастность: перенос между источниками и искажения маркеров.

- leave_one_source_out: учим на четырёх источниках, тестируем на пятом.
- distortions: у общей модели «гасим» маркеры на тесте (нет отправителя,
  нет ссылок) и смотрим, как падают метрики.
- unmasked_text: оцениваем текстовую модель на нетекстированном тексте —
  сколько информации утекает из ссылок, если их не маскировать.
"""

import pandas as pd

from .evaluate import metrics
from .models import GeneralModel, TextModel
from .train import load_split, numeric_table

SOURCES = ["ceas", "enron", "ling", "nazario", "spamassassin"]


def leave_one_source_out(kind="text", seed=0):
    tr = load_split("train")
    out = {}
    for s in SOURCES:
        trm = tr[tr["src"] != s]
        tem = tr[tr["src"] == s]
        if kind == "text":
            model = TextModel(seed).fit(trm["text_masked"], trm["label"])
            proba = model.predict_proba(tem["text_masked"])[:, 1]
        elif kind == "general":
            model = GeneralModel(seed).fit(
                trm["text_masked"], numeric_table(trm), trm["label"]
            )
            proba = model.predict_proba(tem["text_masked"], numeric_table(tem))[:, 1]
        else:
            raise ValueError(kind)
        out[s] = metrics(tem["label"], proba)
    return out


def distort_general(seed=0):
    """Общая модель; на тесте гасим группу маркеров и меряем падение."""
    tr, te = load_split("train"), load_split("test")
    model = GeneralModel(seed).fit(tr["text_masked"], numeric_table(tr), tr["label"])
    num = numeric_table(te)

    out = {"all_markers": metrics(te["label"], model.predict_proba(te["text_masked"], num)[:, 1])}

    no_sender = num.copy()
    snd_cols = [c for c in num.columns if c.startswith("snd_")]
    no_sender[snd_cols] = 0
    if "snd_missing" in no_sender:
        no_sender["snd_missing"] = 1
    out["no_sender"] = metrics(
        te["label"], model.predict_proba(te["text_masked"], no_sender)[:, 1]
    )

    no_links = num.copy()
    url_cols = [c for c in num.columns if c.startswith("url_")]
    no_links[url_cols] = 0
    if "has_links" in no_links:
        no_links["has_links"] = 0
    out["no_links"] = metrics(
        te["label"], model.predict_proba(te["text_masked"], no_links)[:, 1]
    )
    return out


def unmasked_text(seed=0):
    """Сколько утекает из непромаскированных ссылок: обучаем на маскированном,
    тестируем на исходном тексте."""
    tr, te = load_split("train"), load_split("test")
    model = TextModel(seed).fit(tr["text_masked"], tr["label"])
    out = {
        "masked_test": metrics(te["label"], model.predict_proba(te["text_masked"])[:, 1]),
        "unmasked_test": metrics(te["label"], model.predict_proba(te["combined_text"].astype(str))[:, 1]),
    }
    return out