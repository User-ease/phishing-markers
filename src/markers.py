"""Маркеры писем: маскировка ссылок и флаги покрытия.

Функции здесь чистые (без моделей и без побочных эффектов), чтобы их
можно было проверить тестами до обучения.
"""

import math
import re

TOKEN = "urllink"
URL_LIKE = re.compile(r"""(?:https?://|www\.)[^\s<>"')]+""", re.IGNORECASE)


def as_url_list(urls):
    """Приводит столбец urls (список, numpy array, None, NaN, строка) к списку строк."""
    if urls is None:
        return []
    if isinstance(urls, float) and math.isnan(urls):
        return []
    if isinstance(urls, str):
        return [urls] if urls.strip() else []
    return [str(u) for u in urls]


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