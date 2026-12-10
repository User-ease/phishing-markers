"""Единая точка запуска обучения и оценки.

    python -m src.train --model url --seed 0
    python -m src.train --all --seed 0

Результаты: results/<model>_seed<seed>.json, модели: models/<model>_seed<seed>.joblib.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import by_source, metrics
from .features import sender_features, url_features
from .models import FeatureModel, GeneralModel, TextModel

DATA = Path("data")
RESULTS = Path("results")
MODELS = Path("models")
ALL_MODELS = ["url", "text", "sender", "general"]


def load_split(name):
    return pd.read_parquet(DATA / f"{name}_prepared.parquet")


def url_table(df):
    return pd.DataFrame([url_features(u) for u in df["urls"]], index=df.index)


def sender_table(df):
    return pd.DataFrame([sender_features(s) for s in df["sender"]], index=df.index)


def numeric_table(df):
    """Табличные признаки для общей модели: ссылки + отправитель + флаг ссылок."""
    num = pd.concat([url_table(df), sender_table(df)], axis=1)
    num["has_links"] = (df["url_count"] > 0).astype(int)
    return num


def _finish(kind, seed, model, y_true, y_src, proba):
    res = {
        "model": kind,
        "seed": seed,
        "metrics": metrics(y_true, proba),
        "by_source": by_source(y_true, y_src, proba),
    }
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    (RESULTS / f"{kind}_seed{seed}.json").write_text(json.dumps(res, indent=2))
    model.save(MODELS / f"{kind}_seed{seed}.joblib")
    return res


def train_one(kind, seed):
    tr, te = load_split("train"), load_split("test")

    if kind == "url":
        ut, ue = url_table(tr), url_table(te)
        keep_tr, keep_te = ut["url_n"] > 0, ue["url_n"] > 0
        model = FeatureModel(seed).fit(ut[keep_tr], tr["label"][keep_tr])
        proba = model.predict_proba(ue[keep_te])[:, 1]
        return _finish(kind, seed, model, te["label"][keep_te], te["src"][keep_te], proba)

    if kind == "sender":
        st, se = sender_table(tr), sender_table(te)
        keep_tr, keep_te = st["snd_missing"] == 0, se["snd_missing"] == 0
        model = FeatureModel(seed).fit(st[keep_tr], tr["label"][keep_tr])
        proba = model.predict_proba(se[keep_te])[:, 1]
        return _finish(kind, seed, model, te["label"][keep_te], te["src"][keep_te], proba)

    if kind == "text":
        model = TextModel(seed).fit(tr["text_masked"], tr["label"])
        proba = model.predict_proba(te["text_masked"])[:, 1]
        return _finish(kind, seed, model, te["label"], te["src"], proba)

    if kind == "general":
        model = GeneralModel(seed).fit(
            tr["text_masked"], numeric_table(tr), tr["label"]
        )
        proba = model.predict_proba(te["text_masked"], numeric_table(te))[:, 1]
        return _finish(kind, seed, model, te["label"], te["src"], proba)

    raise ValueError(f"unknown model: {kind}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ALL_MODELS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    kinds = ALL_MODELS if args.all else [args.model]
    for kind in kinds:
        res = train_one(kind, args.seed)
        print(kind, args.seed, res["metrics"])


if __name__ == "__main__":
    main()