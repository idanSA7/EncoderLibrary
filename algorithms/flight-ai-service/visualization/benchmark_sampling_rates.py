import sys
import time
from pathlib import Path

service_root = Path(__file__).resolve().parent.parent
catboost_dir = service_root / "app" / "core" / "cat_boost"
algorithms_root = service_root.parent

for p in (str(service_root), str(catboost_dir)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error

from catboost_config import DEFAULT_DATASET_RELATIVE_PATH, FEATURE_COLUMNS, TrainingConfig
from catboost_trainer import VortexCatBoostModel
from trainer import split_flights_train_test

RATES_HZ = (1.0, 0.5, 0.2, 0.1)


def main() -> None:
    base_path = algorithms_root / DEFAULT_DATASET_RELATIVE_PATH
    features = list(FEATURE_COLUMNS)
    target_col = TrainingConfig.TARGET_COLUMN
    group_col = TrainingConfig.GROUP_COLUMN

    # פיצול קבוע של טיסות אימון ומבחן ב-1Hz להשוואה הוגנת בין כל התדרים
    df_1hz = pd.read_parquet(base_path)
    train_1hz, test_1hz = split_flights_train_test(df_1hz)
    train_ids = set(train_1hz[group_col].unique())
    actual_per_flight = test_1hz.groupby(group_col)[target_col].sum()

    results = []
    for hz in RATES_HZ:
        path = base_path if hz == 1.0 else base_path.with_name(f"{base_path.stem}_{hz:g}hz.parquet")
        if not path.exists():
            print(f"[SKIP] Missing file: {path.name}")
            continue

        df_hz = df_1hz if hz == 1.0 else pd.read_parquet(path)
        train_df = df_hz[df_hz[group_col].isin(train_ids)]

        model = VortexCatBoostModel()
        start = time.perf_counter()
        model.train_model(train_df[features], train_df[target_col], test_1hz[features], test_1hz[target_col])
        train_sec = time.perf_counter() - start

        preds = model.predict_cost(test_1hz)
        pred_per_flight = pd.Series(preds, index=test_1hz.index).groupby(test_1hz[group_col]).sum()
        pct_err = (pred_per_flight - actual_per_flight).abs() / actual_per_flight * 100.0

        results.append({
            "rate": f"{hz:g}Hz ({int(round(1 / hz))}s)",
            "train_rows": len(train_df),
            "train_sec": round(train_sec, 2),
            "r2": round(float(r2_score(test_1hz[target_col], preds)), 4),
            "rmse": round(float(root_mean_squared_error(test_1hz[target_col], preds)), 4),
            "mean_flight_err_%": round(float(pct_err.mean()), 2),
            "p95_flight_err_%": round(float(np.percentile(pct_err, 95)), 2),
        })

    print("\n=== CatBoost Sampling Rate Comparison (Evaluated on Identical 1Hz Test Flights) ===")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()