"""Build the grouped benchmark from the pinned corpus or the local legacy cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.features import sender_features, url_features
from src.markers import message_urls, normalized_content, strict_text
from src.splits import canonical, check_splits, content_hash, duplicate_groups, split_corpus

DATASET = "amrithanandini/phishing-email-rich-dataset-v2"
REVISION = "8063e4a0f6f5d6ebffcbdc339e2e3001cf9b71b1"
DATA = Path("data")
OUTPUT = DATA / "verified"
COLUMNS = ["src", "label", "body", "combined_text", "sender", "urls"]


def input_corpus(use_legacy_cache):
    if use_legacy_cache:
        return pd.concat(
            [pd.read_parquet(DATA / f"{split}_prepared.parquet", columns=COLUMNS)
             .assign(original_split=split) for split in ("train", "test")],
            ignore_index=True,
        )
    from huggingface_hub import hf_hub_download

    return pd.concat(
        [pd.read_parquet(hf_hub_download(
            repo_id=DATASET, repo_type="dataset", revision=REVISION,
            filename=f"data/{split}-00000-of-00001.parquet",
        ), columns=COLUMNS).assign(original_split=split) for split in ("train", "test")],
        ignore_index=True,
    )


def source_stats(frame):
    result = []
    for keys, rows in frame.groupby(["split", "src"], sort=True):
        result.append({
            "split": keys[0], "source": keys[1], "n": len(rows),
            "positive": int(rows["label"].sum()),
            "groups": int(rows["group"].nunique()),
            "has_links": int(rows["has_links"].sum()),
            "has_sender": int(rows["has_sender"].sum()),
            "has_both": int((rows["has_links"] & rows["has_sender"]).sum()),
        })
    return result


def prepare(frame):
    if not set(frame["label"].unique()) <= {0, 1}:
        raise ValueError("Expected binary source labels")
    raw = frame["combined_text"].map(normalized_content).tolist()
    bodies = frame["body"].map(normalized_content).tolist()
    text, url_rows, sender_rows = [], [], []
    for message, supplied_urls, sender in zip(raw, frame["urls"], frame["sender"], strict=True):
        url_rows.append(url_features(message_urls(message, supplied_urls)))
        sender_rows.append(sender_features(sender))
        text.append(strict_text(message, supplied_urls, sender))

    grouping = duplicate_groups(raw, text, bodies)
    audit = pd.DataFrame({
        "old_split": frame["original_split"],
        "key": [content_hash(canonical(message)) for message in text],
        "label": frame["label"],
    })
    old_train_keys = set(audit.loc[audit["old_split"] == "train", "key"])
    overlap = int(audit.loc[audit["old_split"] == "test", "key"].isin(old_train_keys).sum())
    conflicts = audit.groupby("key")["label"].nunique()
    empty = pd.Series([not bool(canonical(message)) for message in text])
    disputed = audit["key"].isin(set(conflicts[conflicts > 1].index)) & ~empty
    excluded = empty | disputed

    derived = pd.concat(
        [frame[["src", "label"]], pd.DataFrame(url_rows), pd.DataFrame(sender_rows)], axis=1,
    ).assign(text_masked=text, group=grouping)
    derived = derived.loc[~excluded].copy()
    derived["has_links"] = derived["url_n"].gt(0)
    derived["has_sender"] = derived["snd_missing"].eq(0)
    derived["split"] = split_corpus(derived)
    by_split = [p for _, p in derived.groupby("split")]
    check_splits(*by_split)
    if any(part["label"].nunique() != 2 for part in by_split):
        raise ValueError("Every main benchmark partition must contain both labels")

    group_sizes = derived.groupby("group").size()
    summary = {
        "input_rows": len(frame),
        "excluded_empty_after_redaction": int(empty.sum()),
        "excluded_conflicting_identical_text": int(disputed.sum()),
        "old_test_strict_overlap": overlap,
        "retained_rows": len(derived),
        "groups": int(group_sizes.size),
        "groups_with_multiple_rows": int(group_sizes.gt(1).sum()),
        "largest_group": int(group_sizes.max()),
        "groups_shared_across_sources": int(derived.groupby("group")["src"].nunique().gt(1).sum()),
        "coverage": source_stats(derived),
    }
    return derived.reset_index(drop=True), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-cache", action="store_true",
                        help="Use local data/{train,test}_prepared.parquet as raw input")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    reports, summary = prepare(input_corpus(args.legacy_cache))
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as scratch:
        parquet = Path(scratch) / "benchmark.parquet"
        reports.to_parquet(parquet, index=False)
        with parquet.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        summary.update(
            dataset=DATASET,
            revision=None if args.legacy_cache else REVISION,
            input_kind="legacy_cache" if args.legacy_cache else "pinned_hugging_face",
            benchmark_sha256=checksum,
        )
        manifest = Path(scratch) / "manifest.json"
        manifest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(parquet, args.output / parquet.name)
        os.replace(manifest, args.output / manifest.name)
    print(json.dumps({k: v for k, v in summary.items() if k != "coverage"}, indent=2), flush=True)
    print(f"Coverage by source and split: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
