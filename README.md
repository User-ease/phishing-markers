# Phishing markers: Link, Text or Sender?

Курсовой проект по курсу «Deep Learning in Cybersecurity» (AITU, 2026–2027).
Команда: Арсен Айтаев, Alan Ekhlakov, Aidos Suyundik (GitHub-аккаунты соавторов — позже).
Гипотеза: маркеры ссылок, текста и отправителя по-разному работают при
переносе между источниками писем и при искажениях (маскировка ссылок,
отсутствие отправителя). Сравниваем три специалиста и общую модель, а также
способы их объединения.

## Структура

- `src/markers.py` — чистые функции маркеров (маскировка ссылок, флаги покрытия)
- `scripts/prepare_data.py` — скачивание набора и сохранение подготовленных данных в `data/`
- `tests/test_markers.py` — тесты маркеров
- `notebooks/00_setup.ipynb` — проверка окружения и маскировки в Colab

## Запуск

В Colab: File → Upload notebook → `notebooks/00_setup.ipynb`, затем Runtime → Run all.

Локально: `pip install -r requirements.txt`, затем
`python -m scripts.prepare_data` и `pytest tests/`.

## Данные

Основной набор: `amrithanandini/phishing-email-rich-dataset-v2`
(63 323 train / 15 831 test; источники ceas, enron, spamassassin, ling, nazario).
Готовые файлы в `data/` в git не хранятся.