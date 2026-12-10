"""Тесты маркеров: запускать pytest из корня репозитория."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.markers import URL_LIKE, TOKEN, as_url_list, has_links, has_sender, mask_links


def test_two_links_one_token():
    out = mask_links("Visit https://a.example.com/now and http://b.io/x",
                     ["https://a.example.com/now", "http://b.io/x"])
    assert out == "Visit urllink and"
    assert out.count(TOKEN) == 1
    assert not URL_LIKE.search(out)


def test_no_links_unchanged():
    out = mask_links("no links here", [])
    assert out == "no links here"
    assert TOKEN not in out


def test_none_and_nan_urls():
    assert mask_links("www.site.org link", None) == "urllink link"
    assert mask_links(None, float("nan")) == ""


def test_listed_url_prefix():
    out = mask_links("a https://x.com b https://x.com/p c",
                     ["https://x.com", "https://x.com/p"])
    assert out == "a urllink b c"
    assert not URL_LIKE.search(out)


def test_many_links_collapse_to_one():
    out = mask_links("multi http://x.io one http://y.io two http://z.io end", [])
    assert out.count(TOKEN) == 1
    assert not URL_LIKE.search(out)


def test_as_url_list_types():
    assert as_url_list(None) == []
    assert as_url_list(float("nan")) == []
    assert as_url_list("") == []
    assert as_url_list(["a", "b"]) == ["a", "b"]
    assert as_url_list("a") == ["a"]


def test_has_links():
    assert has_links(0) is False
    assert has_links(3) is True
    assert has_links(None) is False
    assert has_links(float("nan")) is False


def test_has_sender():
    assert has_sender(None) is False
    assert has_sender(float("nan")) is False
    assert has_sender("") is False
    assert has_sender("  ") is False
    assert has_sender("a@b.c") is True