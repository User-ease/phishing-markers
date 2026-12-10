"""Признаки по группам маркеров: ссылки, отправитель, текст.

Чистые функции: на вход — строка письма/ссылки/отправителя, на выход —
словарь фиксированных ключей. Одинаковые ключи у всех писем, поэтому
pd.DataFrame из списка словарей собирается без пробелов.
"""

import math
from collections import Counter
from ipaddress import ip_address
from urllib.parse import urlsplit

from .markers import as_url_list, parse_sender

# Public providers are a feature with no assumed direction of effect.
POPULAR_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "aol.com", "icloud.com", "mail.ru", "yandex.ru", "gmx.com",
}

def _hostname(url):
    try:
        parsed = urlsplit(url if "://" in url or url.startswith("//") else "//" + url)
        return (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _is_ip(hostname):
    try:
        ip_address(hostname)
        return True
    except ValueError:
        return False


def _entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def url_features(urls):
    """Признаки списка ссылок письма."""
    us = as_url_list(urls)
    live = [host for u in us if (host := _hostname(u))]
    lengths = [len(u) for u in us]
    return {
        "url_n": len(us),
        "url_has_ip": int(any(_is_ip(h) for h in live)),
        "url_max_len": max(lengths) if lengths else 0,
        "url_mean_len": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "url_n_hosts": len(set(live)),
        "url_has_www": int(any(h.startswith("www.") for h in live)),
    }


def sender_features(sender):
    """Признаки строки отправителя; при отсутствии — snd_missing=1 и нули."""
    _, address = parse_sender(sender)
    if not address:
        return {
            "snd_missing": 1,
            "snd_len": 0, "snd_dom_len": 0, "snd_digits": 0,
            "snd_hyphens": 0, "snd_entropy": 0.0, "snd_popular": 0,
        }
    domain = address.rpartition("@")[2]
    return {
        "snd_missing": 0,
        "snd_len": len(address),
        "snd_dom_len": len(domain),
        "snd_digits": sum(c.isdigit() for c in address),
        "snd_hyphens": address.count("-"),
        "snd_entropy": round(_entropy(domain), 4),
        "snd_popular": int(domain.lower() in POPULAR_DOMAINS),
    }


def text_features(text):
    """Простые статистики текста (для анализа ошибок и каскадов)."""
    t = str(text or "")
    words = t.split()
    letters = [c for c in t if c.isalpha()]
    upper = sum(1 for c in letters if c.isupper())
    return {
        "txt_len": len(t),
        "txt_n_words": len(words),
        "txt_upper_ratio": (upper / len(letters)) if letters else 0.0,
        "txt_has_excl": int("!" in t),
    }
