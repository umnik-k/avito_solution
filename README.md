# Ранжирование объявлений в поиске

## Структура

- `src/avito/config.py` — пути, список признаков, параметры модели
- `src/avito/features.py` — построение признаков (базовые + групповые)
- `src/avito/train.py` — обучение финальной модели
- `src/avito/predict.py` — предсказание и сборка `submission.csv`
- `src/avito/pack_submission.py` — упаковка ответа в `submission-top10.txt`
- `models/` — сохранённая модель и список признаков
- `data/` — исходные CSV (не входят в репозиторий из-за размера)
- `submission.csv` — промежуточный файл с прогнозами
- `submission-top10.txt` — упакованный ответ для отправки на платформу

## Данные

Перед запуском положите исходные файлы в `data/`:

- `data/train.csv`
- `data/test.csv`
- `data/sample_submission.csv`

## Запуск

Из корня проекта (используется `uv`, зависимости из `pyproject.toml` / `uv.lock`):

```bash
uv sync
uv run src/avito/train.py
uv run src/avito/predict.py
uv run src/avito/pack_submission.py submission.csv --candidates data/test.csv --output submission-top10.txt
```

## Модель

LightGBM LambdaRank с `label_gain=[0, 1, 2, 3]` — точно соответствует
целевой метрике (`target / log₂(i+1)`). Параметры: `num_leaves=31`,
`min_data_in_leaf=200`, `learning_rate=0.03`, `num_boost_round=50`.
Обучение на всех днях 0–4 без early stopping.

## Валидация

TimeSplit: train дни 0–2, val дни 3–4 (12 335 выдач с позитивами).

| Модель | NDCG@10 |
|---|---|
| LambdaRank | 0.2917 |
| pctr как скор | 0.2628 |
| random | 0.1714 |

## Признаки (35)

- базовые: `pctr`, `log_price`, `log_age`, `category`, `location_id`
- user: `user_known`, `user_history_present`, `user_views_7d`, ...
- флаги аномалий: `price_is_zero`, `price_is_huge`, `age_lt_1day`
- флаги пропусков: `user_saw_item`, `has_logcat_history`, `has_query`, `has_title`
- текст: `q_len`, `t_len`, `word_overlap`
- групповые (внутри `search_id`): `price_rank`, `age_rank`, `pctr_rank`,
  `overlap_rank`, `*_vs_median`, `search_size`, `logcat_share`
