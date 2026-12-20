import json

import lightgbm as lgb
import pandas as pd
from config import (
    FEATURES,
    FEATURES_PATH,
    MODEL_DIR,
    MODEL_PATH,
    NUM_BOOST_ROUND,
    PARAMS,
    TARGET,
    TRAIN_PATH,
)
from features import build_features


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train...")
    train = pd.read_csv(TRAIN_PATH)

    print("Building features...")
    train = build_features(train)
    train = train.sort_values("search_id").reset_index(drop=True)

    group = train.groupby("search_id", sort=False).size().to_numpy()

    ds = lgb.Dataset(
        train[FEATURES],
        label=train[TARGET],
        group=group,
    )

    print(f"Training LambdaRank ({NUM_BOOST_ROUND} rounds)...")
    model = lgb.train(PARAMS, ds, num_boost_round=NUM_BOOST_ROUND)

    MODEL_PATH.write_text(model.model_to_string(), encoding="utf-8")
    FEATURES_PATH.write_text(json.dumps(FEATURES), encoding="utf-8")

    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved features: {FEATURES_PATH}")


if __name__ == "__main__":
    main()
