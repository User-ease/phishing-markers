"""Compare local classical predictions to the archived AP and ROC-AUC, and omit the largest test group."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from src.evaluate import metrics
from src.robustness import SCENARIOS, remove_markers
from src.train import INPUT, RESULTS, load_benchmark


def paired_group_interval(labels, groups, text, general, repeats=1000, seed=41):
    """Resample entire groups jointly for both fitted models on the common cohort."""
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repeats):
        sample = rng.integers(len(unique), size=len(unique))
        weights = np.bincount(sample, minlength=len(unique))[inverse]
        if np.unique(labels[weights > 0]).size < 2:
            continue
        text_ap = average_precision_score(labels, text, sample_weight=weights)
        general_ap = average_precision_score(labels, general, sample_weight=weights)
        differences.append(general_ap - text_ap)
    low, high = np.quantile(differences, [0.025, 0.975])
    estimate = average_precision_score(labels, general) - average_precision_score(labels, text)
    return dict(groups=len(unique), rows=len(labels), repeats=repeats, valid=len(differences),
                seed=seed, general_minus_text_ap=round(estimate, 6),
                percentile_95=[round(float(low), 6), round(float(high), 6)])


def check(data, models, report):
    frame, checksum = load_benchmark(data)
    if checksum != report["input_sha256"]:
        raise ValueError("Benchmark checksum differs from the archived classical report")
    test = frame.loc[frame["split"].eq("test")]
    common = (test["has_links"] & test["has_sender"]).to_numpy()
    labels = test["label"].to_numpy()
    group = int(test["group"].value_counts().idxmax())
    keep = test["group"].ne(group).to_numpy()
    with models.open("rb") as handle:
        model_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    study, thresholds = joblib.load(models)
    encoded = study.encode(test)
    clean = study.predict(test, encoded, include_ablations=True)
    full = np.ones(len(test), dtype=bool)
    deltas = {"average_precision": [], "roc_auc": []}
    for scenario, missing in SCENARIOS.items():
        variant = study.predict(remove_markers(test, missing), encoded) if missing else clean
        affected = np.zeros(len(test), dtype=bool)
        for family, flag in (("url_", "has_links"), ("snd_", "has_sender")):
            if family in missing:
                affected |= test[flag].to_numpy()
        for row in report["metrics"]:
            if row["scenario"].removesuffix("_clean_reference") != scenario:
                continue
            masks = {"all_emails": full, "both_markers": common, "affected": affected,
                     "source": test["src"].eq(row["source"]).to_numpy()}
            mask = masks[row["scope"]]
            model = row["model"]
            scores = clean if row["scenario"].endswith("_clean_reference") else variant
            actual = metrics(labels[mask], scores[model][mask], thresholds[model])
            for metric, values in deltas.items():
                observed, archived = actual[metric], row[metric]
                if (observed is None) != (archived is None):
                    raise ValueError(f"{model} {scenario}: undefined {metric} mismatch")
                if archived is not None:
                    values.append((abs(observed - archived), dict(model=model, scope=row["scope"],
                                  source=row["source"], scenario=row["scenario"], local=observed, colab=archived)))
    effects = {}
    for model in ("text", "general", "stacked"):
        effects[model] = {}
        for name, mask in (("all", full), ("excluding_largest", keep)):
            result = metrics(labels[mask], clean[model][mask], thresholds[model])
            effects[model][name] = {k: result[k] for k in ("average_precision", "roc_auc", "fp", "fn")}
    return dict(benchmark_sha256=checksum, local_model_sha256=model_digest, rows=len(report["metrics"]),
                compared={k: len(v) for k, v in deltas.items()},
                largest_difference={k: max(v, key=lambda pair: pair[0])[1] for k, v in deltas.items()},
                max_absolute_delta={k: round(max(d for d, _ in v), 6) for k, v in deltas.items()},
                headline_clean_ap_delta=max(round(d, 6) for d, row in deltas["average_precision"]
                    if row["scenario"] == "clean" and row["scope"] in {"all_emails", "both_markers"}),
                common_cohort_bootstrap=paired_group_interval(
                    labels[common], test["group"].to_numpy()[common],
                    clean["text"][common], clean["general"][common]),
                excluded_group=group, excluded=int((~keep).sum()), remaining=int(keep.sum()),
                excluded_with_both_markers=int((~keep & common).sum()), sensitivity=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=INPUT)
    parser.add_argument("--models", type=Path, default=RESULTS / "classical_models.joblib")
    parser.add_argument("--report", type=Path, default=RESULTS / "colab_full/classical.json")
    args = parser.parse_args()
    print(json.dumps(check(args.data, args.models, json.loads(args.report.read_text())), indent=2))
