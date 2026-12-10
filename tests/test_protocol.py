"""Regression tests for evaluation and isolation of feature families."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import metrics, validation_threshold
from src.features import sender_features
from src.fusion import fixed_mean
from src.markers import message_urls, strict_text
from src.robustness import remove_markers, source_holdouts
from src.splits import check_splits, duplicate_groups, split_corpus


def test_text_redaction_removes_spaced_urls_sender_and_marker():
    raw = (
        "Alex Example [SEP] Policy update.\n"
        "> From: Alex Example <alex@example.com>\n"
        "Review http : / / example . org / entry and reply to alex @ example . com. "
        "Existing urllink marker."
    )
    cleaned = strict_text(raw, [], "Alex Example <alex@example.com>")
    assert "Policy update" in cleaned
    for cue in ("Alex Example", "example", "urllink", "http", "From:"):
        assert cue not in cleaned
    assert message_urls(raw, []) == ["http://example.org/entry"]


def test_parsed_sender_features_use_address():
    clean = sender_features("analyst@gmail.com")
    decorated = sender_features('"Data Team" <analyst@gmail.com>')
    assert decorated == clean
    assert decorated["snd_popular"] == 1
    assert sender_features("Display name only")["snd_missing"] == 1


def test_exact_and_template_duplicates_share_a_group():
    a = "Please review the requested document with our team before the next weekly meeting and bring the summary for case number 42"
    b = a.replace("42", "43")
    grouped = duplicate_groups(["Mail A", "Mail B", "MAIL A", "Other"], [a, b, "Unrelated", "Different"], [""] * 4)
    assert grouped[0] == grouped[1] == grouped[2]
    assert grouped[3] != grouped[0]


def test_partitions_keep_groups_intact_and_check_rejects_overlap():
    frame = pd.DataFrame({
        "src": ["a"] * 24 + ["b"] * 24,
        "label": [0, 1] * 24,
        "group": [i // 2 for i in range(48)],
    })
    frame["split"] = split_corpus(frame)
    check_splits(*(chunk for _, chunk in frame.groupby("split")))
    assert set(frame["split"]) == {"train", "validation", "test"}
    with pytest.raises(ValueError, match="crosses"):
        check_splits(frame.iloc[:1], frame.iloc[1:2])


def test_source_holdout_purges_groups_found_in_held_out_source():
    frame = pd.DataFrame({
        "src": ["a"] * 20 + ["b"] * 20,
        "label": [0, 1] * 20,
        "group": [0, *range(1, 20), 0, *range(21, 40)],
    })
    source, train, validation, test, purged = next(source_holdouts(frame))
    assert source == "a"
    assert purged == 1
    assert set(train["src"]) == {"b"}
    assert 0 not in train["group"].tolist() + validation["group"].tolist()
    assert 0 in test["group"].tolist()


def test_absent_markers_do_not_dilute_fixed_mean():
    scores = np.asarray([[0.8, np.nan, np.nan], [0.6, 0.4, np.nan], [np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(fixed_mean(scores), [0.8, 0.5, np.nan], equal_nan=True)


def test_robustness_removes_numeric_family_and_sets_its_flag():
    rows = pd.DataFrame(dict(text_masked=["body"], url_n=[2], snd_missing=[0], snd_len=[12],
                             has_links=[True], has_sender=[True]))
    result = remove_markers(rows, ("snd_",))
    assert result.iloc[0].to_dict() == {
        "text_masked": "body", "url_n": 2, "snd_missing": 1, "snd_len": 0,
        "has_links": True, "has_sender": False,
    }
    assert rows["has_sender"].iat[0]


def test_auc_is_undefined_for_single_class_and_absent_scores_reduce_coverage():
    silent = metrics([1, 1], [0.7, np.nan], threshold=0.5)
    assert silent["roc_auc"] is None
    assert silent["fpr"] is None
    assert silent["scored"] == 1
    assert silent["coverage"] == 0.5
    assert validation_threshold([0, 1, 1], [0.1, 0.6, 0.7]) == 0.6


def test_neural_training_and_predictions_with_empty_text_vector():
    torch = pytest.importorskip("torch")
    from scipy.sparse import csr_matrix

    from src.neural import NeuralModel

    torch.set_num_threads(2)
    text = csr_matrix([[0.2, 0.0], [0.0, 0.5], [0.0, 0.0], [0.0, 1.0]])
    markers = pd.DataFrame({"sender": [0.0, 1.0, 0.0, 1.0]})
    y = [0, 1, 0, 1]
    model = NeuralModel(seed=0, epochs=1).fit(text, markers, y, text, markers, y)
    scores = model.predict(text, markers)
    assert model.selected_epoch == 1
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()
