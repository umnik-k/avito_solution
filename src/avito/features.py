import numpy as np
import pandas as pd


def _word_overlap(q, t):
    if not isinstance(q, str) or not isinstance(t, str):
        return np.nan
    qs = set(q.lower().split())
    ts = set(t.lower().split())
    return len(qs & ts) / len(qs) if qs else np.nan


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Базовые
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["log_age"] = np.log1p(df["item_age_days"].clip(lower=0))
    # Аномалии
    df["price_is_zero"] = (df["price"] == 0).astype(int)
    df["price_is_huge"] = (df["price"] > 1e8).astype(int)
    df["age_lt_1day"] = (df["item_age_days"] < 1).astype(int)
    # Пропуски = сигнал
    df["user_saw_item"] = df["user_item_hours_since_view"].notna().astype(int)
    df["has_logcat_history"] = df["user_logcat_view_share_7d"].notna().astype(int)
    df["has_query"] = df["query"].notna().astype(int)
    df["has_title"] = df["title"].notna().astype(int)
    # Заполнение
    for c in [
        "user_item_hours_since_view",
        "user_logcat_view_share_7d",
        "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
    ]:
        df[c] = df[c].fillna(-1)
    # Текст
    df["q_len"] = df["query"].fillna("").str.len()
    df["t_len"] = df["title"].fillna("").str.len()
    df["word_overlap"] = [_word_overlap(q, t) for q, t in zip(df["query"], df["title"])]
    df["word_overlap"] = df["word_overlap"].fillna(-1)
    return df


def add_group_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("search_id")
    df["price_rank"] = g["price"].rank(pct=True)
    df["age_rank"] = g["item_age_days"].rank(pct=True)
    df["pctr_rank"] = g["pctr"].rank(pct=True)
    df["overlap_rank"] = g["word_overlap"].rank(pct=True)
    df["price_vs_median"] = df["price"] / g["price"].transform("median").replace(
        0, np.nan
    )
    df["age_vs_median"] = df["item_age_days"] - g["item_age_days"].transform("median")
    df["pctr_vs_median"] = df["pctr"] - g["pctr"].transform("median")
    df["overlap_vs_median"] = df["word_overlap"] - g["word_overlap"].transform("median")
    df["search_size"] = g["item_id"].transform("size")
    df["logcat_share"] = (
        df["user_logcat_views_7d"] / df["user_views_7d"].replace(0, np.nan)
    ).fillna(0)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    return add_group_features(add_features(df))
