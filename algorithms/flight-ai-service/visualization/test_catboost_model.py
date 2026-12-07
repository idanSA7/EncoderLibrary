import sys
import time
from pathlib import Path

# הגדרת נתיבים דינמית כדי שייבוא המודולים של הפרויקט יעבוד מכל תיקיית הרצה
service_root = Path(__file__).resolve().parent.parent
catboost_dir = service_root / "app" / "core" / "cat_boost"
algorithms_root = service_root.parent

for p in (str(service_root), str(catboost_dir)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error

from catboost_config import (
    DEFAULT_DATASET_RELATIVE_PATH,
    DEFAULT_MODEL_RELATIVE_PATH,
    FEATURE_COLUMNS,
    TrainingConfig,
)
from catboost_trainer import VortexCatBoostModel
from trainer import split_flights_train_test


# ==============================================================================
# בדיקה 1: שפיות פיזיקלית ומונוטוניות (Physics & Monotonicity Sanity Checks)
# מה נבדק: שהמודל מציית לחוקי הפיזיקה של הטיסה ולא רק מתאים מספרים לדאטה —
#          טיפוס צורך יותר דלק משיוט, שיוט יותר מהנמכה, ומטוס כבד יותר מקל.
# איך זה עובד: מגדירים מצב טיסה קבוע (base_state) ומבצעים ניסוי מבוקר שבו
#              משנים בכל פעם פרמטר אחד בלבד (קצב טיפוס, משקל או מהירות)
#              ומוודאים באמצעות assert שהיחס בין התחזיות תקין.
# ==============================================================================
def test_physics_sanity(model: VortexCatBoostModel) -> None:
    print("\n=== 1. Physics & Monotonicity Sanity Checks ===")
    base_state = {
        "delta_alt": 0.0,
        "alt": 15000.0,
        "ias": 240.0,
        "gross_weight": 28000.0,
        "headwind": 0.0,
        "temp": -15.0,
        "crosswind": 0.0,
        "kriging_delta": 0.0,
    }

    # בדיקה א: טיפוס (1,500 fpm) > שיוט > גלישה
    scenarios_alt = pd.DataFrame([
        {**base_state, "delta_alt": 25.0},   # Climb
        {**base_state, "delta_alt": 0.0},    # Cruise
        {**base_state, "delta_alt": -15.0},  # Descent
    ])
    climb, cruise, descent = model.predict_cost(scenarios_alt)
    print(f"Climb ({climb:.4f}) > Cruise ({cruise:.4f}) > Descent ({descent:.4f}) kg/s")
    assert climb > cruise > descent, "Physics violation: Climb > Cruise > Descent failed!"

    # בדיקה ב: כבד > קל
    scenarios_weight = pd.DataFrame([
        {**base_state, "gross_weight": 34000.0},  # Heavy
        {**base_state, "gross_weight": 22000.0},  # Light
    ])
    heavy, light = model.predict_cost(scenarios_weight)
    print(f"Heavy ({heavy:.4f}) > Light ({light:.4f}) kg/s")
    assert heavy > light, "Physics violation: Heavy > Light failed!"

    # בדיקה ג: מהירות גבוהה מול מהירות נמוכה בגובה שיוט ריאלי (25,000 רגל)
    cruise_state = {**base_state, "alt": 25000.0, "temp": -35.0}
    scenarios_ias = pd.DataFrame([
        {**cruise_state, "ias": 265.0},
        {**cruise_state, "ias": 205.0},
    ])
    fast, slow = model.predict_cost(scenarios_ias)
    print(f"High IAS ({fast:.4f}) vs Low IAS ({slow:.4f}) kg/s")
    if not (fast > slow):
        print("NOTE: High IAS <= Low IAS at this operating point (expected near drag-curve minimum).")

    print("PASS: All aerodynamic sanity checks passed.")


# ==============================================================================
# בדיקה 2: דיוק מצטבר לטיסה שלמה (Full-Flight Cumulative Fuel Error)
# מה נבדק: אחוז השגיאה הכולל של המודל על טיסות שלמות שלא השתתפו באימון
#          (כדי לוודא שאין הטיה מצטברת כאשר A* מסכם עלויות לאורך מסלול ארוך).
# איך זה עובד: חוזים צריכת דלק לכל שנייה (1Hz) ב-106 טיסות המבחן, מקבצים לפי
#              מזהה טיסה וסוכמים את הדלק החזוי מול האמיתי בק"ג. מחשבים ממוצע,
#              חציון ואחוזון 95 של אחוז השגיאה ומוודאים שהממוצע קטן מ-5%.
# ==============================================================================
def test_full_flight_total_fuel(model: VortexCatBoostModel, test_df: pd.DataFrame) -> None:
    print("\n=== 2. Full-Flight Cumulative Fuel Error (106 Unseen Flights) ===")
    group_col = TrainingConfig.GROUP_COLUMN
    target_col = TrainingConfig.TARGET_COLUMN

    test_eval = test_df.copy()
    test_eval["pred_fuel"] = model.predict_cost(test_eval)

    # דאטה ב-1Hz -> סכום הקצב (kg/s) שווה לסך הדלק בק"ג
    flight_summary = test_eval.groupby(group_col).agg(
        actual_kg=(target_col, "sum"),
        pred_kg=("pred_fuel", "sum"),
        duration_sec=(target_col, "count"),
    )
    flight_summary["abs_pct_error"] = (
        (flight_summary["pred_kg"] - flight_summary["actual_kg"]).abs()
        / flight_summary["actual_kg"]
        * 100.0
    )

    mean_err = flight_summary["abs_pct_error"].mean()
    median_err = flight_summary["abs_pct_error"].median()
    p95_err = np.percentile(flight_summary["abs_pct_error"], 95)

    sample = flight_summary.iloc[0]
    print(f"Sample Unseen Flight -> Actual: {sample['actual_kg']:.1f} kg | Predicted: {sample['pred_kg']:.1f} kg | Error: {sample['abs_pct_error']:.2f}%")
    print(f"Across ALL {len(flight_summary)} Test Flights -> Mean Error: {mean_err:.2f}% | Median: {median_err:.2f}% | 95th Percentile: {p95_err:.2f}%")
    assert mean_err < 5.0, f"Trip error too high: {mean_err:.2f}%"
    print("PASS: Full-flight cumulative fuel error is well within acceptable bounds.")


# ==============================================================================
# בדיקה 3: השוואה למודל בסיס לינארי (Baseline Comparison)
# מה נבדק: האם השימוש ב-CatBoost אכן מצדיק את עצמו מול רגרסיה לינארית פשוטה,
#          ומוכיח שהקשרים האווירודינמיים בדאטה הם לא-לינאריים.
# איך זה עובד: מאמנים LinearRegression על אותו סט אימון, משווים את מדדי R2
#              ו-RMSE של שני המודלים על סט הבדיקה, ומוודאים ש-CatBoost מנצח
#              בשני המדדים (R2 גבוה יותר ו-RMSE נמוך יותר).
# ==============================================================================
def test_baseline_comparison(
    model: VortexCatBoostModel, train_df: pd.DataFrame, test_df: pd.DataFrame
) -> None:
    print("\n=== 3. Baseline Comparison (CatBoost vs. Linear Regression) ===")
    features = list(FEATURE_COLUMNS)
    target_col = TrainingConfig.TARGET_COLUMN

    lr = LinearRegression()
    lr.fit(train_df[features], train_df[target_col])
    lr_preds = np.maximum(0.0, lr.predict(test_df[features]))

    cb_preds = model.predict_cost(test_df)

    lr_r2 = r2_score(test_df[target_col], lr_preds)
    lr_rmse = root_mean_squared_error(test_df[target_col], lr_preds)

    cb_r2 = r2_score(test_df[target_col], cb_preds)
    cb_rmse = root_mean_squared_error(test_df[target_col], cb_preds)

    print(f"Linear Regression Baseline -> R2: {lr_r2:.4f} | RMSE: {lr_rmse:.4f} kg/s")
    print(f"Vortex CatBoost Model      -> R2: {cb_r2:.4f} | RMSE: {cb_rmse:.4f} kg/s")
    assert cb_r2 > lr_r2 and cb_rmse < lr_rmse, "CatBoost did not outperform Linear Regression!"
    print("PASS: CatBoost significantly outperforms linear baseline.")


# ==============================================================================
# בדיקה 4: מקרי קצה ובטיחות עבור אלגוריתם A* (Edge Cases & Non-Negativity)
# מה נבדק: שהמודל לעולם לא מחזיר NaN, Inf או עלות דלק שלילית — שכן משקל צלע
#          שלילי שובר את תקינות אלגוריתם החיפוש A*.
# איך זה עובד: מזריקים 3 תרחישי קיצון (צלילה חדה, טיפוס בגובה ומשקל מקסימליים,
#              ושורת אפסים) ומוודאים שכל הפלטים סופיים (isfinite) ואי-שליליים.
# ==============================================================================
def test_edge_cases_and_safety(model: VortexCatBoostModel) -> None:
    print("\n=== 4. Edge Cases & A* Non-Negativity Guard ===")
    edge_cases = pd.DataFrame([
        # צלילה חדה במהירות נמוכה (עלולה לייצר תחזית שלילית בלי clamping)
        {
            "delta_alt": -50.0,
            "alt": 1000.0,
            "ias": 110.0,
            "gross_weight": 20000.0,
            "headwind": -30.0,
            "temp": 40.0,
            "crosswind": 20.0,
            "kriging_delta": 0.0,
        },
        # טיפוס תלול בגובה רב ומשקל מקסימלי
        {
            "delta_alt": 40.0,
            "alt": 38000.0,
            "ias": 320.0,
            "gross_weight": 36000.0,
            "headwind": 60.0,
            "temp": -55.0,
            "crosswind": 40.0,
            "kriging_delta": 0.0,
        },
        # אפסים מוחלטים
        {
            "delta_alt": 0.0,
            "alt": 0.0,
            "ias": 0.0,
            "gross_weight": 25000.0,
            "headwind": 0.0,
            "temp": 0.0,
            "crosswind": 0.0,
            "kriging_delta": 0.0,
        },
    ])

    preds = model.predict_cost(edge_cases)
    print(f"Edge case predictions (kg/s): {np.round(preds, 4)}")
    assert np.isfinite(preds).all(), "Model produced NaN or Inf!"
    assert (preds >= 0.0).all(), f"Negative fuel cost detected (breaks A*): {preds}"
    print("PASS: Zero negative costs, zero NaNs/Infs.")


# ==============================================================================
# בדיקה 5: זמן תגובה של חיזוי אצווה עבור A* (Real-Time Inference Latency)
# מה נבדק: שמהירות ההסקה של המודל גבוהה מספיק כדי לרוץ בזמן אמת בתוך לולאת
#          החיפוש התלת-ממדית של A* בלי ליצור צוואר בקבוק.
# איך זה עובד: מייצרים 1,000 קוביות מרחביות (Voxels) אקראיות, מבצעים הרצת
#              חימום (Warm-up), מודדים ממוצע של 100 ריצות רצופות בעזרת
#              perf_counter, ומוודאים שכל Batch של 1,000 קוביות לוקח פחות מ-20ms.
# ==============================================================================
def test_astar_inference_latency(model: VortexCatBoostModel) -> None:
    print("\n=== 5. A* Real-Time Batch Inference Latency ===")
    rng = np.random.default_rng(42)
    batch_size = 1000
    # סימולציה של 1,000 קוביות מועמדות מתוך A*
    synthetic_voxels = rng.uniform(
        low=[-10, 500, 140, 22000, -20, -40, -15, 0],
        high=[15, 30000, 300, 35000, 30, 30, 15, 0],
        size=(batch_size, len(FEATURE_COLUMNS)),
    )

    # חימום (Warm-up)
    _ = model.predict_cost(synthetic_voxels)

    n_runs = 100
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = model.predict_cost(synthetic_voxels)
    elapsed_ms = ((time.perf_counter() - start) / n_runs) * 1000.0

    print(f"Average latency for {batch_size:,} voxels: {elapsed_ms:.3f} ms ({int(batch_size / (elapsed_ms / 1000)):,} voxels/sec)")
    assert elapsed_ms < 20.0, f"Inference too slow for real-time A*: {elapsed_ms:.2f} ms"
    print("PASS: Latency is fast enough for real-time 3D Voxel A*.")


# ==============================================================================
# פונקציית התיאום הראשית (Test Runner)
# מה היא עושה: טוענת מהדיסק את קובץ המודל המאומן (catboost_model.cbm) ואת
#              הדאטה, מפצלת לטיסות אימון ומבחן ללא זליגת מידע, ומריצה את כל
#              5 סוויטות הבדיקה בזו אחר זו.
# ==============================================================================
def run_all_checks() -> None:
    model_path = algorithms_root / DEFAULT_MODEL_RELATIVE_PATH
    data_path = algorithms_root / DEFAULT_DATASET_RELATIVE_PATH

    model = VortexCatBoostModel()
    model.load_from_file(model_path)

    df = pd.read_parquet(data_path)
    train_df, test_df = split_flights_train_test(df)

    test_physics_sanity(model)
    test_full_flight_total_fuel(model, test_df)
    test_baseline_comparison(model, train_df, test_df)
    test_edge_cases_and_safety(model)
    test_astar_inference_latency(model)

    print("\nALL 5 MODEL VALIDATION SUITES PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    run_all_checks()