"""Тесты признаков: одинаковые ключи, корректность флагов."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import sender_features, text_features, url_features


def test_url_features_empty():
    f = url_features([])
    assert f["url_n"] == 0
    assert f["url_has_ip"] == 0
    assert f["url_max_len"] == 0
    assert f["url_mean_len"] == 0.0


def test_url_features_ip_host():
    f = url_features(["http://192.168.1.1/login"])
    assert f["url_has_ip"] == 1
    assert f["url_n"] == 1
    assert f["url_n_hosts"] == 1


def test_url_features_host_extraction():
    f = url_features(["https://sub.example.com/path?a=1", "https://other.org/x"])
    assert f["url_n"] == 2
    assert f["url_n_hosts"] == 2


def test_sender_missing_variants():
    for s in ("", None, "   ", float("nan")):
        assert sender_features(s)["snd_missing"] == 1


def test_sender_popular_and_entropy():
    f = sender_features("spam@Gmail.com")
    assert f["snd_missing"] == 0
    assert f["snd_popular"] == 1
    assert f["snd_entropy"] > 0


def test_sender_corporate():
    f = sender_features("it-support@bank-ceas.kz")
    assert f["snd_popular"] == 0
    assert f["snd_hyphens"] == 2  # дефисы во всей строке отправителя


def test_keys_consistent():
    assert set(url_features(["http://a.com"])) == set(url_features([]))
    assert set(sender_features("x@y.com")) == set(sender_features(""))
    assert set(text_features("hi")) == set(text_features(""))


def test_text_features():
    f = text_features("URGENT!!! act now")
    assert f["txt_has_excl"] == 1
    assert f["txt_n_words"] == 3
    assert 0.0 <= f["txt_upper_ratio"] <= 1.0