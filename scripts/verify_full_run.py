"""Cross-check a Colab full-run export against the matching local benchmark."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from scripts.prepare_data import source_stats
from src.models import ABLATIONS, BASELINE
from src.robustness import SCENARIOS, source_holdouts
from src.splits import canonical, check_splits, content_hash
from src.train import load_benchmark

FILES = {"dataset_manifest.json", "classical.json", "transfer.json", "neural.json"}
SUITES = ("classical", "transfer", "neural")
SOURCES = {"ceas", "enron", "ling", "nazario", "spamassassin"}
SEEDS = {0, 1, 2}
NEURAL_MODELS = {"neural_text", "neural_fusion"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rounded(actual, expected):
    if expected is None:
        return actual is None
    return (
        isinstance(actual, (int, float))
        and math.isfinite(actual)
        and abs(actual - expected) <= 0.00000051
    )


def read_export(archive):
    with ZipFile(archive) as zipped:
        require(len(zipped.namelist()) == len(FILES) and set(zipped.namelist()) == FILES,
                "Unexpected JSON export members")
        require(zipped.testzip() is None, "Damaged archive member")
        manifest = json.loads(zipped.read("dataset_manifest.json"))
        reports = {name: json.loads(zipped.read(f"{name}.json")) for name in SUITES}
    return manifest, reports


def verify_boundaries(report, benchmark):
    observed = {item["source"]: item for item in report["boundaries"]}
    require(set(observed) == SOURCES and len(report["boundaries"]) == len(SOURCES),
            "Incomplete source holdout evaluation")
    checks = []
    for source, train, validation, held, purged in source_holdouts(benchmark):
        expected = observed[source]
        require(len(held) == expected["test"], f"{source}: holdout size")
        require(int(held["label"].sum()) == expected["test_positive"], f"{source}: holdout labels")
        require(purged == expected["purged_other_rows"], f"{source}: purged groups")
        require(len(train) == expected["train"], f"{source}: training size")
        rows = [r for r in report["metrics"] if r["source"] == source]
        for model in BASELINE:
            thresholds = {r["threshold"] for r in rows if r["model"] == model}
            require(len(thresholds) == 1, f"{source}: inconsistent {model} threshold")
        checks.append(dict(source=source, test=len(held), labels=int(held["label"].nunique()),
                           purged=purged, train=len(train), inferred_validation=len(validation)))
    return checks


def cohort(report, row, benchmark, test):
    source = row["source"]
    if report == "transfer":
        rows = benchmark.loc[benchmark["src"].eq(source)]
    elif row["scope"] == "source":
        rows = test.loc[test["src"].eq(source)]
    else:
        rows = test

    scenario = row["scenario"]
    without_links = scenario in {"without_links", "without_links_or_sender"}
    without_sender = scenario in {"without_sender", "without_links_or_sender"}
    if row["scope"] == "both_markers":
        rows = rows.loc[rows["has_links"] & rows["has_sender"]]
    elif row["scope"] == "affected":
        affected = scenario.removesuffix("_clean_reference")
        selected = (
            (rows["has_links"] & (affected in {"without_links", "without_links_or_sender"}))
            | (rows["has_sender"] & (affected in {"without_sender", "without_links_or_sender"}))
        )
        rows = rows.loc[selected]

    if row["model"] == "links":
        scored = rows.loc[rows["has_links"] & (not without_links)]
    elif row["model"] == "sender":
        scored = rows.loc[rows["has_sender"] & (not without_sender)]
    else:
        scored = rows
    return len(rows), len(scored), int(scored["label"].sum())


def verify_row(report, row, benchmark, test):
    key = (report, row["model"], row["scope"], row["source"], row["scenario"], row.get("seed"))
    n, scored, positive = cohort(report, row, benchmark, test)
    require((row["n"], row["scored"], row["positives"]) == (n, scored, positive),
            f"{key}: cohort counts")
    require(rounded(row["coverage"], scored / n if n else None), f"{key}: coverage")
    for name in ("average_precision", "roc_auc"):
        value = row[name]
        valid = isinstance(value, (int, float)) and 0 <= value <= 1
        require(valid if 0 < positive < scored else value is None, f"{key}: {name}")

    fields = ("tp", "fp", "tn", "fn")
    tp, fp, tn, fn = (row[name] for name in fields)
    require(type(row["threshold"]) in (float, int) and 0 <= row["threshold"] <= 1,
            f"{key}: invalid validation threshold")
    if not scored:
        require(all(row[k] is None for k in (*fields, "accuracy", "precision", "recall", "f1", "fpr")), f"{key}: undefined operating point")
        return key
    require(all(isinstance(row[k], int) and row[k] >= 0 for k in fields), f"{key}: confusion counts")
    require(tp + fp + tn + fn == scored and tp + fn == positive, f"{key}: confusion count totals")
    expected = {
        "accuracy": (tp + tn) / scored,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }
    for name, value in expected.items():
        require(rounded(row[name], value), f"{key}: recomputed {name}")
    return key


def verify_neural_report(report):
    pairings = {(m, seed) for m in NEURAL_MODELS for seed in SEEDS}
    selections = report["validation_selections"]
    require(len(selections) == 6 and {(r["model"], r["seed"]) for r in selections} == pairings,
            "Incomplete PyTorch seed selections")
    epochs = {(r["model"], r["seed"]): r for r in selections}
    for row in report["metrics"]:
        selected = epochs[(row["model"], row["seed"])]
        require(1 <= selected["epoch"] <= 6 and row["threshold"] == selected["threshold"],
                "Neural epoch or threshold mismatch")
    summaries = {(r["model"], r["scenario"], r["scope"]): r for r in report["summary"]}
    actual = pd.DataFrame(report["metrics"]).groupby(["model", "scenario", "scope"])
    require(len(summaries) == len(report["summary"]) and set(summaries) == set(actual.groups), "Missing neural means and seed deviations")
    for key, rows in actual:
        require(len(rows) == 3 and set(rows["seed"]) == SEEDS, f"{key}: missing seeds")
        ap = rows["average_precision"].tolist()
        require(rounded(summaries[key]["ap_mean"], statistics.mean(ap)), f"{key}: AP mean")
        require(rounded(summaries[key]["ap_sd"], statistics.stdev(ap)), f"{key}: AP sample SD")


def verify_classical_errors(report, test):
    thresholds = report["operating_thresholds"]
    main = {row["model"]: row for row in report["metrics"]
            if row["scenario"] == "clean" and row["scope"] == "all_emails"}
    expected_models = set(BASELINE) | set(ABLATIONS)
    require(set(thresholds) == set(main) == expected_models, "Missing classical models")
    require(all(row["threshold"] == thresholds[row["model"]] for row in report["metrics"]),
            "Classical thresholds changed between test slices")
    sample_audit = report["sample_errors"]
    require(set(sample_audit) == {"text", "general", "stacked"}, "Missing error samples")
    for model, errors in sample_audit.items():
        for kind, label, field in (("false_positive", 0, "fp"), ("false_negative", 1, "fn")):
            samples = errors[kind]
            require(len({item["row"] for item in samples}) == len(samples) == min(10, main[model][field]),
                    f"{model}: error sample size")
            for sample in samples:
                require(sample["row"] in test.index, f"{model}: error outside the main test")
                item = test.loc[sample["row"]]
                require((item["src"], item["group"], item["label"]) ==
                        (sample["source"], sample["group"], label), f"{model}: error sample metadata")
                delta = sample["score"] - thresholds[model]
                require(delta >= -0.00000051 if label == 0 else delta <= 0.00000051,
                        f"{model}: sample score conflicts with decision")


def verify(archive, data):
    manifest, reports = read_export(archive)
    benchmark, checksum = load_benchmark(data)
    require(checksum == manifest["benchmark_sha256"], "Local and hosted benchmark checksums differ")
    require(len(benchmark) == manifest["retained_rows"], "Wrong benchmark size")
    require(benchmark["group"].nunique() == manifest["groups"], "Wrong number of benchmark groups")

    require(manifest["coverage"] == source_stats(benchmark), "Manifest source coverage mismatch")

    partitions = {name: rows for name, rows in benchmark.groupby("split")}
    require(set(partitions) == {"train", "validation", "test"}, "Unexpected split names")
    check_splits(*partitions.values())
    keys = benchmark["text_masked"].map(lambda text: content_hash(canonical(text)))
    shared = benchmark.assign(content_hash=keys).groupby("content_hash")["split"].nunique().gt(1)
    require(not shared.any(), "Identical canonical model text crosses benchmark splits")
    sizes = {name: len(rows) for name, rows in partitions.items()}
    test = partitions["test"]
    clean_scopes = [("all_emails", None), ("both_markers", None),
                    *(("source", source) for source in SOURCES)]
    classical_keys = {(model, scope, source, "clean", None)
                      for model in (*BASELINE, *ABLATIONS) for scope, source in clean_scopes}
    for scenario in set(SCENARIOS) - {"clean"}:
        for model in BASELINE:
            classical_keys.update({(model, "all_emails", None, scenario, None),
                                   (model, "affected", None, scenario, None),
                                   (model, "affected", None, scenario + "_clean_reference", None)})
    scopes = ("all_emails", "both_markers")
    expected_keys = {
        "classical": classical_keys,
        "transfer": {(model, scope, source, "clean", None)
                     for model in BASELINE for source in SOURCES for scope in scopes},
        "neural": {(model, scope, None, scenario, seed)
                   for model in NEURAL_MODELS for seed in SEEDS for scope in scopes
                   for scenario in (SCENARIOS if model == "neural_fusion" else ("clean",))},
    }
    for name, report in reports.items():
        require(report["mode"] == "full" and report["input_sha256"] == checksum and
                report["partition_sizes"] == sizes, f"{name}: run metadata")
        row_keys = [verify_row(name, row, benchmark, test) for row in report["metrics"]]
        require(len(set(row_keys)) == len(row_keys) and {key[1:] for key in row_keys} == expected_keys[name],
                f"{name}: missing or duplicate metric rows")

    verify_classical_errors(reports["classical"], test)
    source_checks = verify_boundaries(reports["transfer"], benchmark)
    verify_neural_report(reports["neural"])
    with archive.open("rb") as file:
        export_checksum = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(export_sha256=export_checksum, benchmark_sha256=checksum, partition_sizes=sizes,
                exact_text_keys_across_splits=int(shared.sum()),
                metric_rows={name: len(r["metrics"]) for name, r in reports.items()},
                transfer=source_checks, neural_training_runs=len(reports["neural"]["validation_selections"]),
                scope="Checks saved reports and actual cohorts. Does not refit models or recompute rank metrics from predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/verified"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(verify(args.archive, args.data), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
