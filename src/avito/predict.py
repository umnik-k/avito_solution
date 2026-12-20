import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from config import (
    FEATURES_PATH,
    MODEL_PATH,
    SAMPLE_PATH,
    SUBMISSION_PATH,
    TEST_PATH,
)
from features import build_features


def main():
    features = json.loads(FEATURES_PATH.read_text())
    model = lgb.Booster(model_str=MODEL_PATH.read_text(encoding="utf-8"))

    print("Loading test...")
    test = pd.read_csv(TEST_PATH)

    print("Building features...")
    test = build_features(test)

    print("Predicting...")
    test["score"] = model.predict(test[features])

    sample = pd.read_csv(SAMPLE_PATH)
    submission = sample.drop(columns=["score"], errors="ignore").merge(
        test[["search_id", "item_id", "score"]],
        on=["search_id", "item_id"],
        how="left",
    )

    assert submission["score"].notna().all(), "NaN in score"
    assert np.isfinite(submission["score"]).all(), "inf in score"

    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Saved submission: {SUBMISSION_PATH} shape={submission.shape}")
    print(submission["score"].describe())


if __name__ == "__main__":
    main()
