"""Маркеры писем: маскировка ссылок и флаги покрытия.

Функции здесь чистые (без моделей и без побочных эффектов), чтобы их
можно было проверить тестами до обучения.
"""

import math
import re
import unicodedata
from email.utils import parseaddr
from html import unescape

TOKEN = "urllink"
URL_LIKE = re.compile(r"""(?:https?://|www\.)[^\s<>"')]+""", re.IGNORECASE)
SPACED_URL = re.compile(
    r"\b(?:https?\s*:\s*/\s*/\s*|www\s*\.\s*)"
    r"[\w-]+(?:\s*\.\s*[\w-]+)*"
    r"(?:(?:\s*/\s*|[?#])[\w.%~/?#=&+-]*)?",
    re.IGNORECASE,
)
ADDRESS = re.compile(
    r"(?<![\w@])(?:[\w%+.-]+\s*@\s*(?:[\w-]+\s*\.\s*)+[a-z]{2,24}|"
    r"[\w%+.-]+@[\w-]+)(?![\w.-])",
    re.IGNORECASE,
)
BARE_DOMAIN = re.compile(
    r"(?<![\w@])(?:[a-z0-9-]+\s*\.\s*)+"
    r"(?:com|org|net|edu|gov|info|biz|io|co|uk|ru|de|kz|me|cn|eu|us)(?![\w-])",
    re.IGNORECASE,
)
SENDER_HEADER = re.compile(r"(?im)^\s*(?:>\s*)*(?:from|sender|reply[ -]to)\s*:[^\n]*")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]{0,2048}>")
SEPARATOR = re.compile(r"\[sep\]|\burllink\b", re.IGNORECASE)


def as_url_list(urls):
    """Приводит столбец urls (список, numpy array, None, NaN, строка) к списку строк."""
    if urls is None:
        return []
    if isinstance(urls, float) and math.isnan(urls):
        return []
    if isinstance(urls, str):
        return [urls] if urls.strip() else []
    return [u.strip() for u in urls if isinstance(u, str) and u.strip()]


def normalized_content(text):
    return unicodedata.normalize("NFKC", unescape(text)) if isinstance(text, str) else ""


def parse_sender(sender):
    """Return a display name and address only when the address parses."""
    value = normalized_content(sender).strip()
    if not value:
        return "", ""
    name, address = parseaddr(value)
    local, at, domain = address.rpartition("@")
    if not (at and local and domain and not any(c.isspace() for c in address)):
        return "", ""
    return name.strip(), f"{local}@{domain.lower().rstrip('.')}"


def message_urls(text, urls):
    """Collect supplied and explicitly formatted URLs as strings, offline."""
    text = normalized_content(text)
    contiguous = list(URL_LIKE.finditer(text))
    scrubbed = URL_LIKE.sub(" ", text)
    spaced = [re.sub(r"\s+", "", match.group()) for match in SPACED_URL.finditer(scrubbed)]
    candidates = as_url_list(urls) + [m.group() for m in contiguous] + spaced
    return list(dict.fromkeys(clean for u in candidates if (clean := u.strip().rstrip(".,;:!?]"))))


def strict_text(text, urls, sender=""):
    """Remove structured link and sender cues without leaving a marker token."""
    text = normalized_content(text)
    for url in sorted(set(as_url_list(urls)), key=lambda item: (-len(item), item)):
        text = text.replace(normalized_content(url), " ")
    text = SENDER_HEADER.sub(" ", text)
    text = URL_LIKE.sub(" ", text)
    text = SPACED_URL.sub(" ", text)
    text = ADDRESS.sub(" ", text)
    name, address = parse_sender(sender)
    for value in (address, name if len(name) >= 5 else ""):
        if value:
            text = re.sub(r"(?<!\w)" + re.escape(value) + r"(?!\w)", " ", text, flags=re.IGNORECASE)
    text = BARE_DOMAIN.sub(" ", text)
    text = HTML_TAG.sub(" ", text)
    return " ".join(SEPARATOR.sub(" ", text).split())


def mask_links(text, urls):
    """Заменяет ссылки в тексте на одну метку `urllink` на письмо.

    Специалист по тексту не должен видеть ни самих ссылок, ни их числа:
    первая ссылка заменяется на метку, остальные убираются.
    """
    text = str(text) if text is not None else ""
    mark = "\x00"
    for url in sorted(set(as_url_list(urls)), key=len, reverse=True):
        text = text.replace(url, mark)
    text = URL_LIKE.sub(mark, text)
    first = text.find(mark)
    if first != -1:
        text = text[:first] + " " + TOKEN + " " + text[first + 1:].replace(mark, " ")
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def has_links(url_count):
    """True, если у письма есть хотя бы одна ссылка."""
    if url_count is None:
        return False
    if isinstance(url_count, float) and math.isnan(url_count):
        return False
    return url_count > 0


def has_sender(sender):
    """True, если у письма заполнен отправитель (у enron/ling его нет)."""
    if sender is None:
        return False
    if isinstance(sender, float) and math.isnan(sender):
        return False
    return bool(str(sender).strip())
