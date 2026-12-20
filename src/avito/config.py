from pathlib import Path

# --- Пути ---
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_PATH = DATA_DIR / "sample_submission.csv"

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.txt"
FEATURES_PATH = MODEL_DIR / "features.json"

SUBMISSION_PATH = ROOT / "submission.csv"

# --- Целевая ---
TARGET = "target"

# --- Признаки (35, как в ноутбуке) ---
FEATURES = [
    "pctr",
    "log_price",
    "log_age",
    "category",
    "location_id",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "user_saw_item",
    "has_logcat_history",
    "has_query",
    "has_title",
    "price_is_zero",
    "price_is_huge",
    "age_lt_1day",
    "q_len",
    "t_len",
    "word_overlap",
    "price_rank",
    "age_rank",
    "pctr_rank",
    "overlap_rank",
    "price_vs_median",
    "age_vs_median",
    "pctr_vs_median",
    "overlap_vs_median",
    "search_size",
    "logcat_share",
]

# --- Параметры финальной модели ---
# label_gain=[0,1,2,3] — точно соответствует целевой метрике target/log2(i+1)
PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [10],
    "label_gain": [0, 1, 2, 3],
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "seed": 42,
}

# best_iter на валидации (TimeSplit, дни 0–2 → 3–4) = 31;
# данных в финале в 1.65× больше, ставим 50.
NUM_BOOST_ROUND = 50
