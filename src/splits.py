"""Group identical inputs and near-duplicate templates before evaluation."""

import hashlib
import re
from collections import defaultdict
from itertools import combinations

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold

WORD = re.compile(r"(?u)\b\w+\b")
DIGITS = re.compile(r"\d+")
SPLIT_SEED = 42
MIN_TEMPLATE_WORDS = 20


def canonical(text):
    return " ".join(WORD.findall(text.casefold()))


def content_hash(text):
    return hashlib.blake2b(text.encode(), digest_size=16).digest()


class Groups:
    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, item):
        while self.parents[item] != item:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.parents[max(a, b)] = min(a, b)


def _simhashes(texts):
    vectorizer = HashingVectorizer(
        n_features=2**15, ngram_range=(3, 3), token_pattern=WORD.pattern,
        norm=None, binary=True, alternate_sign=False, dtype=np.float32,
    )
    rng = np.random.default_rng(2026)
    projection = rng.integers(0, 2, size=(vectorizer.n_features, 64), dtype=np.int8)
    projection = projection.astype(np.float32) * 2 - 1
    for start in range(0, len(texts), 1024):
        shingles = vectorizer.transform(texts[start:start + 1024])
        for packed in np.packbits(shingles @ projection > 0, axis=1):
            yield int.from_bytes(packed, byteorder="big")


def duplicate_groups(raw_texts, strict_texts, bodies):
    """Join exact inputs, normalized templates, and similar word-shingle fingerprints."""
    groups = Groups(len(raw_texts))
    raw_seen, strict_seen, body_seen, template_seen = {}, {}, {}, {}
    candidates, texts, lengths = [], [], []
    for row, (raw, strict, body) in enumerate(zip(raw_texts, strict_texts, bodies, strict=True)):
        keys = [(raw_seen, canonical(raw)), (strict_seen, canonical(strict))]
        body = canonical(body)
        strict = keys[1][1]
        length = len(strict.split())
        if len(body.split()) >= MIN_TEMPLATE_WORDS:
            keys.append((body_seen, body))
        if length >= MIN_TEMPLATE_WORDS:
            keys.append((template_seen, DIGITS.sub("0", strict)))
            if content_hash(strict) not in strict_seen:
                candidates.append(row)
                texts.append(strict)
                lengths.append(length)
        for index, value in keys:
            digest = content_hash(value)
            groups.join(row, index.setdefault(digest, row))

    bands = [defaultdict(dict) for _ in range(4)]
    for row, length, fingerprint in zip(candidates, lengths, _simhashes(texts), strict=True):
        for offset, band in enumerate(bands):
            key = (fingerprint >> (16 * offset)) & 0xFFFF
            bucket = band[key]
            for previous_fingerprint, previous_rows in bucket.items():
                if (fingerprint ^ previous_fingerprint).bit_count() <= 3:
                    for previous_length, previous_row in previous_rows.items():
                        if min(length, previous_length) >= 0.8 * max(length, previous_length):
                            groups.join(row, previous_row)
            bucket.setdefault(fingerprint, {}).setdefault(length, row)
    return np.fromiter((groups.root(i) for i in range(len(raw_texts))), dtype=np.int64)


def group_folds(frame, n_splits, seed=SPLIT_SEED):
    strata = frame["src"].astype(str) + ":" + frame["label"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for _, indices in splitter.split(frame, strata, frame["group"]):
        yield frame.iloc[indices]


def split_corpus(frame):
    folds = list(group_folds(frame, 5))
    assignments = {0: "test", 1: "validation"}
    split = np.repeat("train", len(frame)).astype("<U10")
    for i, fold in enumerate(folds):
        split[frame.index.get_indexer(fold.index)] = assignments.get(i, "train")
    return split


def check_splits(*partitions):
    for first, second in combinations(partitions, 2):
        if set(first["group"]) & set(second["group"]):
            raise ValueError("Duplicate group crosses an evaluation boundary")
