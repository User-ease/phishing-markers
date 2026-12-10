"""Run preliminary marker comparisons on the prepared, group-disjoint corpus."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .evaluate import metrics, validation_threshold
from .models import ClassicalStudy, numeric_table, vectorizer
from .robustness import SCENARIOS, remove_markers, source_holdouts
from .splits import check_splits, group_folds

INPUT = Path("data/verified")
RESULTS = Path("results/verified")


def load_benchmark(directory):
    parquet = directory / "benchmark.parquet"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    with parquet.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if checksum != manifest["benchmark_sha256"]:
        raise ValueError("Preparation manifest and benchmark.parquet do not match")
    return pd.read_parquet(parquet), checksum


def validation_roles(validation, train, test):
    blend = next(group_folds(validation, 3))
    operating = validation.drop(blend.index)
    check_splits(train, blend, operating, test)
    if blend["label"].nunique() != 2 or operating["label"].nunique() != 2:
        raise ValueError("Both validation roles require two classes")
    return blend, operating


def _available(frame):
    return (frame["has_links"] & frame["has_sender"]).to_numpy()


def score_rows(frame, scores, thresholds, scope, selected=None, source=None, scenario="clean"):
    if selected is None:
        selected = np.ones(len(frame), dtype=bool)
    y = frame["label"].to_numpy()[selected]
    return [
        dict(model=name, scope=scope, source=source, scenario=scenario,
             **metrics(y, proba[selected], thresholds[name]))
        for name, proba in scores.items()
    ]


def select_thresholds(frame, scores):
    return {name: validation_threshold(frame["label"], proba) for name, proba in scores.items()}


def evaluate_classical(train, validation, test):
    blend, operating = validation_roles(validation, train, test)
    study = ClassicalStudy(train, blend, ablations=True)
    thresholds = select_thresholds(operating, study.predict(operating, include_ablations=True))
    encoded = study.encode(test)
    clean = study.predict(test, encoded, include_ablations=True)
    rows = score_rows(test, clean, thresholds, "all_emails")
    rows.extend(score_rows(test, clean, thresholds, "both_markers", _available(test)))
    for source in sorted(test["src"].unique()):
        within = test["src"].eq(source).to_numpy()
        rows.extend(score_rows(test, clean, thresholds, "source", within, source))

    for name, missing in SCENARIOS.items():
        if not missing:
            continue
        affected = np.zeros(len(test), dtype=bool)
        for prefix, column in (("url_", "has_links"), ("snd_", "has_sender")):
            if prefix in missing:
                affected |= test[column].to_numpy()
        variant = study.predict(remove_markers(test, missing), encoded)
        rows.extend(score_rows(test, variant, thresholds, "all_emails", scenario=name))
        rows.extend(score_rows(test, variant, thresholds, "affected", affected, scenario=name))
        rows.extend(score_rows(test, {k: clean[k] for k in variant}, thresholds,
                               "affected", affected, scenario=name + "_clean_reference"))

    errors = {}
    for name in ("text", "general", "stacked"):
        truth = test["label"].to_numpy()
        probabilities = clean[name]
        prediction = probabilities >= thresholds[name]
        entry = {}
        for kind, mask, confidence in (
            ("false_positive", prediction & (truth == 0), probabilities),
            ("false_negative", ~prediction & (truth == 1), 1 - probabilities),
        ):
            locations = np.flatnonzero(mask)
            identifiers = locations[np.argsort(-confidence[locations], kind="stable")[:10]]
            entry[kind] = [
                dict(row=int(test.index[i]), source=test["src"].iloc[i],
                     group=int(test["group"].iloc[i]), score=round(float(probabilities[i]), 6))
                for i in identifiers
            ]
        errors[name] = entry

    return {"metrics": rows, "operating_thresholds": thresholds, "sample_errors": errors}, study


def evaluate_transfer(frame):
    rows, boundaries = [], []
    for source, train, validation, test, purged in source_holdouts(frame):
        blend, operating = validation_roles(validation, train, test)
        study = ClassicalStudy(train, blend)
        thresholds = select_thresholds(operating, study.predict(operating))
        scores = study.predict(test)
        rows.extend(score_rows(test, scores, thresholds, "all_emails", source=source))
        rows.extend(score_rows(test, scores, thresholds, "both_markers", _available(test), source))
        boundaries.append(dict(source=source, train=len(train), test=len(test),
                               test_positive=int(test["label"].sum()), purged_other_rows=purged))
        print(f"Transfer: {source}, n={len(test)}, purged={purged}", flush=True)
    return {"metrics": rows, "boundaries": boundaries}


def evaluate_neural(train, validation, test, quick):
    import torch
    from .neural import NeuralModel, SEEDS

    torch.set_num_threads(2 if quick else 3)
    torch.use_deterministic_algorithms(True)
    blend, operating = validation_roles(validation, train, test)
    vec = vectorizer()
    train_input = vec.fit_transform(train["text_masked"])
    blend_input = vec.transform(blend["text_masked"])
    operating_input = vec.transform(operating["text_masked"])
    test_input = vec.transform(test["text_masked"])
    rows, selections = [], []
    for seed in SEEDS:
        for marker_mode in ("text", "fusion"):
            name = f"neural_{marker_mode}"
            train_num, blend_num, operating_num = (
                numeric_table(data) if marker_mode == "fusion" else data.iloc[:, :0]
                for data in (train, blend, operating)
            )
            model = NeuralModel(seed, epochs=2 if quick else 6).fit(
                train_input, train_num, train["label"], blend_input, blend_num, blend["label"],
            )
            val_scores = model.predict(operating_input, operating_num)
            thresholds = {name: validation_threshold(operating["label"], val_scores)}
            for scenario, missing in SCENARIOS.items():
                if missing and marker_mode == "text":
                    continue
                variant = remove_markers(test, missing)
                test_num = numeric_table(variant) if marker_mode == "fusion" else test.iloc[:, :0]
                scores = {name: model.predict(test_input, test_num)}
                for scope, mask in (("all_emails", None), ("both_markers", _available(test))):
                    rows.extend(
                        dict(seed=seed, **row) for row in
                        score_rows(test, scores, thresholds, scope, mask, scenario=scenario)
                    )
            selections.append(dict(model=name, seed=seed, epoch=model.selected_epoch,
                                   threshold=thresholds[name]))
            print(f"Neural: {name}, seed={seed}, epoch={model.selected_epoch}", flush=True)
    average = []
    for keys, group in pd.DataFrame(rows).groupby(["model", "scenario", "scope"]):
        ap = group["average_precision"].astype(float)
        average.append(dict(model=keys[0], scenario=keys[1], scope=keys[2],
                            ap_mean=round(float(ap.mean()), 6), ap_sd=round(float(ap.std()), 6)))
    return {"metrics": rows, "summary": average, "validation_selections": selections,
            "torch": torch.__version__, "device": "cpu"}


def _quick_sample(frame):
    chosen = []
    for _, rows in frame.groupby(["split", "src", "label"], sort=True):
        limit = 420 if rows["split"].iat[0] == "train" else 140
        chosen.append(rows.sample(n=min(limit, len(rows)), random_state=91))
    return pd.concat(chosen).sort_index()


def write_result(path, payload):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        scratch = Path(temporary.name)
        try:
            json.dump(payload, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", choices=("classical", "transfer", "neural"))
    parser.add_argument("--all", action="store_true", help="Run all three suites (the default)")
    parser.add_argument("--quick", action="store_true", help="Use a small smoke-test subset")
    args = parser.parse_args(argv)
    if args.all and args.only:
        parser.error("--all and --only are mutually exclusive")
    frame, checksum = load_benchmark(args.input)
    if args.quick:
        frame = _quick_sample(frame)
    directory = args.output or (RESULTS / "smoke" if args.quick else RESULTS)
    directory.mkdir(parents=True, exist_ok=True)
    train, validation, test = (frame.loc[frame["split"].eq(split)].copy()
                               for split in ("train", "validation", "test"))
    check_splits(train, validation, test)
    context = {
        "mode": "smoke" if args.quick else "full",
        "input_sha256": checksum,
        "target": "source label: positive spam/phishing mixture",
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "partition_sizes": dict(train=len(train), validation=len(validation), test=len(test)),
    }
    tasks = [args.only] if args.only else ["classical", "transfer", "neural"]
    with threadpool_limits(limits=2 if args.quick else 3):
        for name in tasks:
            if name == "classical":
                report, study = evaluate_classical(train, validation, test)
                joblib.dump((study, report["operating_thresholds"]), directory / "classical_models.joblib")
            elif name == "transfer":
                report = evaluate_transfer(frame)
            else:
                report = evaluate_neural(train, validation, test, args.quick)
            path = directory / f"{name}.json"
            write_result(path, dict(**context, **report))
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
