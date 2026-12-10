# Phishing markers: Link, Text or Sender?

Курсовой проект по курсу «Deep Learning in Cybersecurity» (AITU, 2026–2027).
Команда: Арсен Айтаев, Alan Ekhlakov, Aidos Suyundik (GitHub-аккаунты соавторов — позже).
Гипотеза: маркеры ссылок, текста и отправителя по-разному работают при
переносе между источниками писем и при искажениях (маскировка ссылок,
отсутствие отправителя). Сравниваем три специалиста и общую модель, а также
способы их объединения.

## Архитектура

- **Baseline / текстовый специалист:** TF-IDF (1–2-граммы) по маскированному
  тексту + логистическая регрессия (`TextModel`).
- **Специалист по ссылкам:** логистическая регрессия на признаках ссылок
  (`FeatureModel` на `url_features`), обучение и оценка только на письмах
  со ссылками.
- **Специалист по отправителю:** то же на признаках отправителя
  (`sender_features`), только на письмах с отправителем.
- **Общая модель:** TF-IDF текста + масштабированные табличные признаки в
  одном LogReg (`GeneralModel`).
- **Объединение:** сумма с постоянными весами и обучаемый stacks
  (`fusion.py`) — сравниваются на подмножестве, где есть все маркеры.

## Структура

- `src/markers.py` — маскировка ссылок и флаги покрытия
- `src/features.py` — признаки по группам маркеров
- `src/models.py` — модели с единым интерфейсом fit/predict_proba/save
- `src/fusion.py` — объединение специалистов
- `src/train.py` — единая точка запуска; `src/evaluate.py` — метрики
- `scripts/prepare_data.py` — подготовка данных в `data/`
- `scripts/run_grid.py` — все модели x три сида
- `tests/` — тесты маркеров и признаков
- `notebooks/` — блокноты для Colab

## Запуск

В Colab: открыть `notebooks/01_baseline.ipynb` (File → Open → GitHub или
Upload) и Runtime → Run all. Репозиторий публичный, блокнот клонирует его сам.

Локально: `pip install -r requirements.txt`, затем
`python -m scripts.prepare_data`, `python -m src.train --all --seed 0`,
`pytest tests/`.

## Данные

Основной набор: `amrithanandini/phishing-email-rich-dataset-v2`
(63 323 train / 15 831 test; источники ceas, enron, spamassassin, ling, nazario).
Готовые файлы, модели и результаты в `data/`, `models/`, `results/` в git не хранятся.