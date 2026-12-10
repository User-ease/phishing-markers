"""Признаки по группам маркеров: ссылки, отправитель, текст.

Чистые функции: на вход — строка письма/ссылки/отправителя, на выход —
словарь фиксированных ключей. Одинаковые ключи у всех писем, поэтому
pd.DataFrame из списка словарей собирается без пробелов.
"""

import math
import re
from collections import Counter

from .markers import as_url_list

# Публичные почтовые домены: фишинг чаще с корпоративного домена.
POPULAR_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "aol.com", "icloud.com", "mail.ru", "yandex.ru", "gmx.com",
}

IP_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def url_features(urls):
    """Признаки списка ссылок письма."""
    us = as_url_list(urls)
    hosts = []
    for u in us:
        rest = u.split("//", 1)[-1]
        host = re.split(r"[/?#]", rest, 1)[0]
        host = host.split("@")[-1].split(":")[0].lower()
        hosts.append(host)
    live = [h for h in hosts if h]
    lengths = [len(u) for u in us]
    return {
        "url_n": len(us),
        "url_has_ip": int(any(IP_RE.match(h) for h in live)),
        "url_max_len": max(lengths) if lengths else 0,
        "url_mean_len": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "url_n_hosts": len(set(live)),
        "url_has_www": int(any(h.startswith("www.") for h in live)),
    }


def sender_features(sender):
    """Признаки строки отправителя; при отсутствии — snd_missing=1 и нули."""
    s = str(sender or "").strip()
    if not s or s.lower() == "nan":
        return {
            "snd_missing": 1,
            "snd_len": 0, "snd_dom_len": 0, "snd_digits": 0,
            "snd_hyphens": 0, "snd_entropy": 0.0, "snd_popular": 0,
        }
    domain = s.rpartition("@")[2] or s
    return {
        "snd_missing": 0,
        "snd_len": len(s),
        "snd_dom_len": len(domain),
        "snd_digits": sum(c.isdigit() for c in s),
        "snd_hyphens": s.count("-"),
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