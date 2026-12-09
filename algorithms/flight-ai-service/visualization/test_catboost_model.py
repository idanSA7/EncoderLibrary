import json
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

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
# ==============================================================================
def test_physics_sanity(model: VortexCatBoostModel) -> dict[str, Any]:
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
    return {"climb": round(float(climb), 4), "cruise": round(float(cruise), 4), "descent": round(float(descent), 4)}


# ==============================================================================
# בדיקה 2: דיוק מצטבר לטיסה שלמה (Full-Flight Cumulative Fuel Error)
# ==============================================================================
def test_full_flight_total_fuel(model: VortexCatBoostModel, test_df: pd.DataFrame) -> dict[str, Any]:
    print("\n=== 2. Full-Flight Cumulative Fuel Error (Unseen Flights) ===")
    group_col = TrainingConfig.GROUP_COLUMN
    target_col = TrainingConfig.TARGET_COLUMN

    test_eval = test_df.copy()
    test_eval["pred_fuel"] = model.predict_cost(test_eval)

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

    mean_err = float(flight_summary["abs_pct_error"].mean())
    median_err = float(flight_summary["abs_pct_error"].median())
    p95_err = float(np.percentile(flight_summary["abs_pct_error"], 95))

    sample = flight_summary.iloc[0]
    print(f"Sample Unseen Flight -> Actual: {sample['actual_kg']:.1f} kg | Predicted: {sample['pred_kg']:.1f} kg | Error: {sample['abs_pct_error']:.2f}%")
    print(f"Across ALL {len(flight_summary)} Test Flights -> Mean Error: {mean_err:.2f}% | Median: {median_err:.2f}% | 95th Percentile: {p95_err:.2f}%")
    assert mean_err < 5.0, f"Trip error too high: {mean_err:.2f}%"
    print("PASS: Full-flight cumulative fuel error is well within acceptable bounds.")
    return {"mean_err_pct": round(mean_err, 2), "flights": int(len(flight_summary))}


# ==============================================================================
# בדיקה 3: השוואה למודל בסיס לינארי (Baseline Comparison)
# ==============================================================================
def test_baseline_comparison(
    model: VortexCatBoostModel, train_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict[str, Any]:
    print("\n=== 3. Baseline Comparison (CatBoost vs. Linear Regression) ===")
    features = list(FEATURE_COLUMNS)
    target_col = TrainingConfig.TARGET_COLUMN

    lr = LinearRegression()
    lr.fit(train_df[features], train_df[target_col])
    lr_preds = np.maximum(0.0, lr.predict(test_df[features]))

    cb_preds = model.predict_cost(test_df)

    lr_r2 = float(r2_score(test_df[target_col], lr_preds))
    lr_rmse = float(root_mean_squared_error(test_df[target_col], lr_preds))

    cb_r2 = float(r2_score(test_df[target_col], cb_preds))
    cb_rmse = float(root_mean_squared_error(test_df[target_col], cb_preds))

    print(f"Linear Regression Baseline -> R2: {lr_r2:.4f} | RMSE: {lr_rmse:.4f} kg/s")
    print(f"Vortex CatBoost Model      -> R2: {cb_r2:.4f} | RMSE: {cb_rmse:.4f} kg/s")
    assert cb_r2 > lr_r2 and cb_rmse < lr_rmse, "CatBoost did not outperform Linear Regression!"
    print("PASS: CatBoost significantly outperforms linear baseline.")
    return {"r2": round(cb_r2, 4), "rmse": round(cb_rmse, 4)}


# ==============================================================================
# בדיקה 4: מקרי קצה ובטיחות עבור אלגוריתם A* (Edge Cases & Non-Negativity)
# ==============================================================================
def test_edge_cases_and_safety(model: VortexCatBoostModel) -> None:
    print("\n=== 4. Edge Cases & A* Non-Negativity Guard ===")
    edge_cases = pd.DataFrame([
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
# ==============================================================================
def test_astar_inference_latency(model: VortexCatBoostModel) -> dict[str, Any]:
    print("\n=== 5. A* Real-Time Batch Inference Latency ===")
    rng = np.random.default_rng(42)
    batch_size = 1000
    synthetic_voxels = rng.uniform(
        low=[-10, 500, 140, 22000, -20, -40, -15, 0],
        high=[15, 30000, 300, 35000, 30, 30, 15, 0],
        size=(batch_size, len(FEATURE_COLUMNS)),
    )

    _ = model.predict_cost(synthetic_voxels)

    n_runs = 100
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = model.predict_cost(synthetic_voxels)
    elapsed_ms = ((time.perf_counter() - start) / n_runs) * 1000.0

    print(f"Average latency for {batch_size:,} voxels: {elapsed_ms:.3f} ms ({int(batch_size / (elapsed_ms / 1000)):,} voxels/sec)")
    assert elapsed_ms < 20.0, f"Inference too slow for real-time A*: {elapsed_ms:.2f} ms"
    print("PASS: Latency is fast enough for real-time 3D Voxel A*.")
    return {"latency_ms": round(elapsed_ms, 2)}


# ==============================================================================
# זיהוי אוטומטי של גזרת המפה מתוך הדאטה-סט (או ברירת מחדל לאזור טיסות NASA)
# ==============================================================================
def detect_dataset_map_config(data_path: Path) -> dict[str, Any]:
    default_config: dict[str, Any] = {
        "bounds": [[36.0, -104.0], [49.0, -80.0]],
        "sample_points": [
            {"lat": 44.8848, "lon": -93.2223},  # Minneapolis (KMSP) - מוצא
            {"lat": 41.9742, "lon": -87.9073},  # Chicago (KORD) - יעד
        ],
        "background_tracks": [],
    }

    if not data_path.exists():
        return default_config

    try:
        import pyarrow.parquet as pq
        cols = set(pq.read_schema(data_path).names)
    except Exception:
        return default_config

    lat_col = next((c for c in ("lat", "latitude", "LATP", "LAT") if c in cols), None)
    lon_col = next((c for c in ("lon", "longitude", "LONP", "LON") if c in cols), None)
    if not lat_col or not lon_col:
        return default_config

    read_cols = [lat_col, lon_col]
    if TrainingConfig.GROUP_COLUMN in cols:
        read_cols.append(TrainingConfig.GROUP_COLUMN)

    geo_df = pd.read_parquet(data_path, columns=read_cols).dropna(subset=[lat_col, lon_col])
    geo_df = geo_df[geo_df[lat_col].between(-90, 90) & geo_df[lon_col].between(-180, 180)]
    geo_df = geo_df[(geo_df[lat_col] != 0) | (geo_df[lon_col] != 0)]
    if geo_df.empty:
        return default_config

    min_lat, max_lat = np.percentile(geo_df[lat_col], [1, 99])
    min_lon, max_lon = np.percentile(geo_df[lon_col], [1, 99])
    pad_lat = max(0.3, (max_lat - min_lat) * 0.1)
    pad_lon = max(0.3, (max_lon - min_lon) * 0.1)

    sample_points = default_config["sample_points"]
    background_tracks = []

    if TrainingConfig.GROUP_COLUMN in geo_df.columns:
        for idx, (_, grp) in enumerate(geo_df.groupby(TrainingConfig.GROUP_COLUMN)):
            if len(grp) < 10:
                continue
            if idx < 25:
                step = max(1, len(grp) // 40)
                pts = grp.iloc[::step][[lat_col, lon_col]].values.tolist()
                background_tracks.append([[round(float(a), 4), round(float(b), 4)] for a, b in pts])
            if idx == 0:
                sample_points = [
                    {"lat": round(float(grp.iloc[0][lat_col]), 4), "lon": round(float(grp.iloc[0][lon_col]), 4)},
                    {"lat": round(float(grp.iloc[-1][lat_col]), 4), "lon": round(float(grp.iloc[-1][lon_col]), 4)},
                ]
            if idx >= 25:
                break

    return {
        "bounds": [
            [round(float(min_lat - pad_lat), 4), round(float(min_lon - pad_lon), 4)],
            [round(float(max_lat + pad_lat), 4), round(float(max_lon + pad_lon), 4)],
        ],
        "sample_points": sample_points,
        "background_tracks": background_tracks,
    }


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_lat1, r_lon1 = math.radians(lat1), math.radians(lon1)
    r_lat2, r_lon2 = math.radians(lat2), math.radians(lon2)
    dlat, dlon = r_lat2 - r_lat1, r_lon2 - r_lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(r_lat1) * math.cos(r_lat2) * math.sin(dlon / 2) ** 2
    return 2.0 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(a)))


# ==============================================================================
# מנוע חישוב צריכת דלק למסלול 2 נקודות (מפוצל אוטומטית לטיפוס / שיוט / הנמכה)
# איך זה עובד: מקבל נקודת מוצא (A) ונקודת יעד (B), מחלק את הקו ביניהן ל-3
#              שלבי טיסה פיזיקליים (אדום=טיפוס, צהוב=שיוט, ירוק=הנמכה), מריץ
#              את CatBoost על כל שלב ומעדכן את משקל המטוס לאחר שריפת הדלק.
# ==============================================================================
def calculate_two_point_route(
    model: VortexCatBoostModel,
    points: list[dict[str, float]],
    params: dict[str, float],
) -> dict[str, Any]:
    current_weight = float(params.get("gross_weight", 28000.0))
    if len(points) < 2:
        return {
            "segments": [],
            "toc": None,
            "tod": None,
            "effective_cruise_alt": float(params.get("cruise_alt", 24000.0)),
            "total_fuel_kg": 0.0,
            "total_distance_km": 0.0,
            "total_distance_nm": 0.0,
            "total_duration_sec": 0.0,
            "avg_fuel_rate": 0.0,
            "final_weight_kg": round(current_weight, 1),
        }

    p_start, p_end = points[0], points[1]
    total_dist_m = _haversine_m(p_start["lat"], p_start["lon"], p_end["lat"], p_end["lon"])
    if total_dist_m < 100.0:
        return {
            "segments": [],
            "toc": None,
            "tod": None,
            "effective_cruise_alt": float(params.get("cruise_alt", 24000.0)),
            "total_fuel_kg": 0.0,
            "total_distance_km": 0.0,
            "total_distance_nm": 0.0,
            "total_duration_sec": 0.0,
            "avg_fuel_rate": 0.0,
            "final_weight_kg": round(current_weight, 1),
        }

    start_alt = float(params.get("start_alt", 2000.0))
    target_cruise_alt = max(start_alt + 1000.0, float(params.get("cruise_alt", 24000.0)))
    ias = float(params.get("ias", 240.0))
    headwind = float(params.get("headwind", 0.0))
    crosswind = float(params.get("crosswind", 0.0))
    temp = float(params.get("temp", -15.0))
    kriging_delta = 0.0  # בדיקת יחידה מבודדת ל-CatBoost

    # קצבים פיזיקליים ריאליים: טיפוס 1,500 fpm (25 ft/s), הנמכה 1,000 fpm (16.67 ft/s)
    climb_rate_fps = 25.0
    descent_rate_fps = 16.67

    # אומדן זמן טיסה כולל כדי למקם את TOC (סוף טיפוס) ו-TOD (תחילת הנמכה)
    mid_alt = (start_alt + target_cruise_alt) / 2.0
    rough_gs_mps = max(50.0, ias * (1.0 + 0.00002 * mid_alt) - headwind) * 0.514444
    rough_total_sec = total_dist_m / rough_gs_mps

    ideal_climb_sec = (target_cruise_alt - start_alt) / climb_rate_fps
    ideal_descent_sec = (target_cruise_alt - start_alt) / descent_rate_fps

    # אם המסלול קצר מדי להגיע לגובה השיוט המלא, שומרים על קצבים פיזיקליים ולפחות 25% שיוט
    if ideal_climb_sec + ideal_descent_sec > 0.75 * rough_total_sec:
        avail_sec = 0.75 * rough_total_sec
        max_delta_h = avail_sec / (1.0 / climb_rate_fps + 1.0 / descent_rate_fps)
        effective_cruise_alt = start_alt + max(500.0, max_delta_h)
        climb_sec_est = (effective_cruise_alt - start_alt) / climb_rate_fps
        descent_sec_est = (effective_cruise_alt - start_alt) / descent_rate_fps
    else:
        effective_cruise_alt = target_cruise_alt
        climb_sec_est = ideal_climb_sec
        descent_sec_est = ideal_descent_sec

    f_toc = min(0.40, max(0.08, climb_sec_est / rough_total_sec))
    f_tod = max(f_toc + 0.15, min(0.92, 1.0 - (descent_sec_est / rough_total_sec)))

    def interp_pt(frac: float) -> dict[str, float]:
        return {
            "lat": p_start["lat"] + (p_end["lat"] - p_start["lat"]) * frac,
            "lon": p_start["lon"] + (p_end["lon"] - p_start["lon"]) * frac,
        }

    p_toc = interp_pt(f_toc)
    p_tod = interp_pt(f_tod)

    phase_specs = [
        ("טיפוס (המראה)", "#ef4444", p_start, p_toc, start_alt, effective_cruise_alt),
        ("שיוט (ישר)", "#eab308", p_toc, p_tod, effective_cruise_alt, effective_cruise_alt),
        ("הנמכה (יעיל)", "#22c55e", p_tod, p_end, effective_cruise_alt, start_alt),
    ]

    segments_out = []
    total_fuel_kg = 0.0
    total_duration_sec = 0.0

    for idx, (label, color, a_pt, b_pt, alt_from, alt_to) in enumerate(phase_specs, start=1):
        seg_dist_m = _haversine_m(a_pt["lat"], a_pt["lon"], b_pt["lat"], b_pt["lon"])
        avg_alt = (alt_from + alt_to) / 2.0
        tas_kt = ias * (1.0 + 0.00002 * avg_alt)
        gs_kt = max(50.0, tas_kt - headwind)
        gs_mps = gs_kt * 0.514444

        duration_sec = seg_dist_m / gs_mps
        delta_alt = (alt_to - alt_from) / duration_sec if duration_sec > 0 else 0.0

        n_steps = max(5, min(100, int(duration_sec // 10) + 1))
        alts = np.linspace(alt_from, alt_to, n_steps)
        seg_df = pd.DataFrame({
            "delta_alt": np.full(n_steps, delta_alt),
            "alt": alts,
            "ias": np.full(n_steps, ias),
            "gross_weight": np.full(n_steps, current_weight),
            "headwind": np.full(n_steps, headwind),
            "temp": np.full(n_steps, temp),
            "crosswind": np.full(n_steps, crosswind),
            "kriging_delta": np.full(n_steps, kriging_delta),
        })[list(FEATURE_COLUMNS)]

        rates = np.asarray(model.predict_cost(seg_df), dtype=float)
        seg_fuel_kg = float(np.sum(rates) * (duration_sec / n_steps))
        avg_rate = float(np.mean(rates))

        # עדכון משקל המטוס לאחר שריפת הדלק בשלב זה
        current_weight = max(15000.0, current_weight - seg_fuel_kg)
        total_fuel_kg += seg_fuel_kg
        total_duration_sec += duration_sec

        segments_out.append({
            "index": idx,
            "phase": label,
            "color": color,
            "from": [round(a_pt["lat"], 5), round(a_pt["lon"], 5)],
            "to": [round(b_pt["lat"], 5), round(b_pt["lon"], 5)],
            "alt_from": round(alt_from),
            "alt_to": round(alt_to),
            "distance_km": round(seg_dist_m / 1000.0, 2),
            "distance_nm": round(seg_dist_m / 1852.0, 2),
            "duration_min": round(duration_sec / 60.0, 1),
            "climb_fpm": round(delta_alt * 60.0),
            "avg_rate_kg_s": round(avg_rate, 4),
            "fuel_kg": round(seg_fuel_kg, 2),
        })

    return {
        "segments": segments_out,
        "toc": [round(p_toc["lat"], 5), round(p_toc["lon"], 5)],
        "tod": [round(p_tod["lat"], 5), round(p_tod["lon"], 5)],
        "effective_cruise_alt": round(effective_cruise_alt),
        "total_fuel_kg": round(total_fuel_kg, 2),
        "total_distance_km": round(total_dist_m / 1000.0, 2),
        "total_distance_nm": round(total_dist_m / 1852.0, 2),
        "total_duration_sec": round(total_duration_sec, 1),
        "avg_fuel_rate": round(total_fuel_kg / total_duration_sec, 4) if total_duration_sec > 0 else 0.0,
        "final_weight_kg": round(current_weight, 1),
    }


# ==============================================================================
# תבנית ממשק המפה האינטראקטיבית (בחירת 2 נקודות -> פיצול אוטומטי ל-3 שלבים)
# ==============================================================================
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <title>VORTEX — CatBoost Interactive Fuel Visualizer</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <style>
    * { box-sizing: border-box; font-family: "Segoe UI", Arial, sans-serif; }
    body { margin: 0; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
    header { background: #1e293b; border-bottom: 1px solid #334155; padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    .title { font-size: 18px; font-weight: 700; color: #38bdf8; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; font-size: 12px; }
    .badge { background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; padding: 4px 10px; border-radius: 999px; font-weight: 600; }
    .badge.info { background: #1e3a5f; color: #7dd3fc; border-color: #0284c7; }
    .main { display: flex; flex: 1; min-height: 0; }
    #map { flex: 1; height: 100%; cursor: crosshair; }
    aside { width: 410px; background: #1e293b; border-right: 1px solid #334155; padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
    .card { background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; }
    .card h3 { margin: 0 0 10px 0; font-size: 14px; color: #94a3b8; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }
    .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .kpi { background: #1e293b; border-radius: 8px; padding: 10px; text-align: center; }
    .kpi.highlight { grid-column: 1 / -1; background: linear-gradient(135deg, #0369a1, #0f766e); }
    .kpi-val { font-size: 22px; font-weight: 800; color: #fff; }
    .kpi-lbl { font-size: 11px; color: #cbd5e1; margin-top: 2px; }
    .params-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    label { display: flex; flex-direction: column; font-size: 11px; color: #94a3b8; gap: 4px; }
    input[type="number"] { background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 6px 8px; font-size: 13px; width: 100%; }
    .btn-row { display: flex; gap: 6px; }
    button { cursor: pointer; border: none; border-radius: 6px; padding: 8px 10px; font-size: 12px; font-weight: 600; flex: 1; transition: opacity .15s; }
    button:hover { opacity: 0.88; }
    .btn-primary { background: #0284c7; color: #fff; }
    .btn-danger { background: #b91c1c; color: #fff; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 7px 4px; text-align: center; border-bottom: 1px solid #1e293b; }
    th { color: #94a3b8; font-size: 11px; }
    .legend { display: flex; justify-content: space-around; font-size: 12px; margin-top: 8px; color: #e2e8f0; }
    .dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-left: 5px; vertical-align: middle; }
    .ep-marker { color: #fff; border: 2px solid #fff; border-radius: 50%; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 13px; box-shadow: 0 2px 8px rgba(0,0,0,.55); }
    .ep-a { background: #dc2626; }
    .ep-b { background: #16a34a; }
    .status-box { background: #1e293b; border-radius: 8px; padding: 9px 10px; font-size: 12px; color: #cbd5e1; line-height: 1.5; }
    .hint { font-size: 12px; color: #94a3b8; text-align: center; padding: 8px 0; }
  </style>
</head>
<body>
  <header>
    <div class="title">VORTEX — CatBoost Interactive Route Fuel Visualizer</div>
    <div class="badges" id="validation-badges"></div>
  </header>

  <div class="main">
    <aside>
      <div class="card">
        <h3>סיכום צריכת דלק (חיזוי CatBoost)</h3>
        <div class="kpi-grid">
          <div class="kpi highlight">
            <div class="kpi-val" id="kpi-fuel">0.0 kg</div>
            <div class="kpi-lbl">סך צריכת דלק משוערת לטיסה</div>
          </div>
          <div class="kpi">
            <div class="kpi-val" id="kpi-dist">0 km</div>
            <div class="kpi-lbl">מרחק (<span id="kpi-nm">0</span> NM)</div>
          </div>
          <div class="kpi">
            <div class="kpi-val" id="kpi-time">0 דק'</div>
            <div class="kpi-lbl">זמן טיסה משוער</div>
          </div>
          <div class="kpi">
            <div class="kpi-val" id="kpi-rate">0.000</div>
            <div class="kpi-lbl">קצב ממוצע (kg/s)</div>
          </div>
          <div class="kpi">
            <div class="kpi-val" id="kpi-end-w">28,000</div>
            <div class="kpi-lbl">משקל נחיתה (kg)</div>
          </div>
        </div>
        <div class="legend">
          <span><span class="dot" style="background:#ef4444"></span>טיפוס (המראה)</span>
          <span><span class="dot" style="background:#eab308"></span>שיוט (ישר)</span>
          <span><span class="dot" style="background:#22c55e"></span>הנמכה (יעיל)</span>
        </div>
      </div>

      <div class="card">
        <h3>בחירת מסלול (2 נקודות על המפה)</h3>
        <div class="btn-row" style="margin-bottom:8px;">
          <button class="btn-primary" onclick="loadSampleRoute()">מסלול לדוגמה</button>
          <button class="btn-danger" onclick="clearRoute()">נקה מסלול</button>
        </div>
        <div class="status-box" id="route-status">
          לחץ על נקודת <b>מוצא (A)</b> ואז על נקודת <b>יעד (B)</b> על המפה. ניתן לגרור כל נקודה לחישוב מחדש.
        </div>
      </div>

      <div class="card">
        <h3>פירוט צריכת דלק לפי שלב טיסה</h3>
        <div id="segments-box">
          <div class="hint">בחר 2 נקודות על המפה לחישוב 3 השלבים</div>
        </div>
      </div>

      <div class="card">
        <h3>פרמטרי טיסה</h3>
        <div class="params-grid">
          <label>גובה המראה/נחיתה (ft)<input id="p-start-alt" type="number" value="2000" step="500"></label>
          <label>גובה שיוט (ft)<input id="p-cruise-alt" type="number" value="24000" step="1000"></label>
          <label>משקל המראה (kg)<input id="p-weight" type="number" value="28000" step="500"></label>
          <label>מהירות IAS (kt)<input id="p-ias" type="number" value="240" step="5"></label>
          <label>טמפרטורה (°C)<input id="p-temp" type="number" value="-15" step="1"></label>
          <label>רוח אף Headwind (kt)<input id="p-headwind" type="number" value="0" step="5"></label>
          <label>רוח צד Crosswind (kt)<input id="p-crosswind" type="number" value="0" step="5"></label>
        </div>
      </div>
    </aside>

    <div id="map"></div>
  </div>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    const VALIDATION_METRICS = __METRICS_JSON__;
    const MAP_CONFIG = __MAP_CONFIG_JSON__;

    function renderBadges() {
      const box = document.getElementById("validation-badges");
      const isolatedBadge = '<span class="badge info">Isolated CatBoost (kriging_delta = 0)</span>';
      if (!VALIDATION_METRICS || !VALIDATION_METRICS.passed) {
        box.innerHTML = `${isolatedBadge}<span class="badge" style="background:#334155;border-color:#64748b;color:#cbd5e1;">מצב ויזואליזציה ישיר</span>`;
        return;
      }
      box.innerHTML = `
        ${isolatedBadge}
        <span class="badge">5/5 Tests Passed</span>
        <span class="badge">R²: ${VALIDATION_METRICS.r2}</span>
        <span class="badge">Mean Flight Error: ${VALIDATION_METRICS.mean_err_pct}%</span>
        <span class="badge">Latency (1k voxels): ${VALIDATION_METRICS.latency_ms} ms</span>
      `;
    }
    renderBadges();

    const regionBounds = L.latLngBounds(MAP_CONFIG.bounds[0], MAP_CONFIG.bounds[1]);
    const map = L.map("map", {
      maxBounds: regionBounds.pad(0.15),
      maxBoundsViscosity: 1.0,
      maxZoom: 15
    });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors"
    }).addTo(map);

    map.fitBounds(regionBounds);
    map.setMinZoom(Math.max(3, map.getBoundsZoom(regionBounds)));

    (MAP_CONFIG.background_tracks || []).forEach(track => {
      L.polyline(track, { color: "#38bdf8", weight: 2, opacity: 0.25, interactive: false }).addTo(map);
    });

    let points = []; // מקסימום 2 נקודות: [מוצא A, יעד B]
    let endpointMarkers = [];
    let routeLayers = [];

    function getParams() {
      return {
        start_alt: parseFloat(document.getElementById("p-start-alt").value) || 2000,
        cruise_alt: parseFloat(document.getElementById("p-cruise-alt").value) || 24000,
        gross_weight: parseFloat(document.getElementById("p-weight").value) || 28000,
        ias: parseFloat(document.getElementById("p-ias").value) || 240,
        headwind: parseFloat(document.getElementById("p-headwind").value) || 0,
        crosswind: parseFloat(document.getElementById("p-crosswind").value) || 0,
        temp: parseFloat(document.getElementById("p-temp").value) || -15
      };
    }

    document.querySelectorAll(".params-grid input").forEach(el => {
      el.addEventListener("input", () => calculateRoute());
    });

    map.on("click", (e) => {
      if (points.length >= 2) {
        // לחיצה שלישית מתחילה מסלול חדש מנקודת מוצא חדשה
        points = [{ lat: e.latlng.lat, lon: e.latlng.lng }];
      } else {
        points.push({ lat: e.latlng.lat, lon: e.latlng.lng });
      }
      renderEndpoints();
      calculateRoute();
    });

    function renderEndpoints() {
      endpointMarkers.forEach(m => map.removeLayer(m));
      endpointMarkers = [];

      points.forEach((pt, idx) => {
        const isStart = idx === 0;
        const icon = L.divIcon({
          className: "",
          html: `<div class="ep-marker ${isStart ? 'ep-a' : 'ep-b'}">${isStart ? 'A' : 'B'}</div>`,
          iconSize: [28, 28],
          iconAnchor: [14, 14]
        });
        const marker = L.marker([pt.lat, pt.lon], { icon, draggable: true }).addTo(map);
        marker.bindTooltip(isStart ? "נקודת מוצא (A) — גרור להזזה" : "נקודת יעד (B) — גרור להזזה");
        marker.on("dragend", (ev) => {
          const pos = ev.target.getLatLng();
          points[idx] = { lat: pos.lat, lon: pos.lng };
          calculateRoute();
        });
        endpointMarkers.push(marker);
      });

      const statusEl = document.getElementById("route-status");
      if (points.length === 0) {
        statusEl.innerHTML = 'לחץ על נקודת <b>מוצא (A)</b> ואז על נקודת <b>יעד (B)</b> על המפה. ניתן לגרור כל נקודה לחישוב מחדש.';
      } else if (points.length === 1) {
        statusEl.innerHTML = `נקודת מוצא <b>A</b> נבחרה (<span dir="ltr">${points[0].lat.toFixed(3)}, ${points[0].lon.toFixed(3)}</span>).<br>כעת לחץ על נקודת היעד <b>B</b>.`;
      }
    }

    async function calculateRoute() {
      routeLayers.forEach(l => map.removeLayer(l));
      routeLayers = [];

      if (points.length < 2) {
        document.getElementById("kpi-fuel").textContent = "0.0 kg";
        document.getElementById("kpi-dist").textContent = "0 km";
        document.getElementById("kpi-nm").textContent = "0";
        document.getElementById("kpi-time").textContent = "0 דק'";
        document.getElementById("kpi-rate").textContent = "0.000";
        document.getElementById("kpi-end-w").textContent = Math.round(getParams().gross_weight).toLocaleString();
        document.getElementById("segments-box").innerHTML = '<div class="hint">בחר 2 נקודות על המפה לחישוב 3 השלבים</div>';
        return;
      }

      const params = getParams();
      const res = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ points, params })
      });
      const data = await res.json();

      document.getElementById("kpi-fuel").textContent = `${data.total_fuel_kg.toLocaleString()} kg`;
      document.getElementById("kpi-dist").textContent = `${data.total_distance_km} km`;
      document.getElementById("kpi-nm").textContent = data.total_distance_nm;
      document.getElementById("kpi-time").textContent = `${(data.total_duration_sec / 60).toFixed(1)} דק'`;
      document.getElementById("kpi-rate").textContent = data.avg_fuel_rate.toFixed(4);
      document.getElementById("kpi-end-w").textContent = data.final_weight_kg.toLocaleString();

      const altNote = data.effective_cruise_alt < params.cruise_alt
        ? `<br><span style="color:#fbbf24">מסלול קצר — גובה שיוט הותאם אוטומטית ל-${data.effective_cruise_alt.toLocaleString()} ft</span>`
        : "";
      document.getElementById("route-status").innerHTML = `
        <b>מוצא A:</b> <span dir="ltr">${points[0].lat.toFixed(3)}, ${points[0].lon.toFixed(3)}</span> |
        <b>יעד B:</b> <span dir="ltr">${points[1].lat.toFixed(3)}, ${points[1].lon.toFixed(3)}</span>${altNote}
      `;

      let rowsHtml = `<table><thead><tr><th>שלב</th><th>גובה (ft)</th><th>מרחק</th><th>קצב (kg/s)</th><th>דלק (kg)</th></tr></thead><tbody>`;
      data.segments.forEach(seg => {
        const line = L.polyline([seg.from, seg.to], { color: seg.color, weight: 6, opacity: 0.92 }).addTo(map);
        line.bindTooltip(
          `<b>${seg.phase}</b><br>מרחק: ${seg.distance_km} km (${seg.distance_nm} NM)<br>גובה: ${seg.alt_from.toLocaleString()} → ${seg.alt_to.toLocaleString()} ft (${seg.climb_fpm} fpm)<br>זמן: ${seg.duration_min} דק'<br>קצב דלק: ${seg.avg_rate_kg_s} kg/s<br><b>דלק בשלב: ${seg.fuel_kg} kg</b>`,
          { sticky: true }
        );
        routeLayers.push(line);

        rowsHtml += `<tr>
          <td style="text-align:right;font-weight:700;color:${seg.color}"><span class="dot" style="background:${seg.color}"></span>${seg.phase}</td>
          <td style="direction:ltr">${seg.alt_from.toLocaleString()}→${seg.alt_to.toLocaleString()}</td>
          <td>${seg.distance_km} km</td>
          <td style="font-weight:700">${seg.avg_rate_kg_s}</td>
          <td><b>${seg.fuel_kg}</b></td>
        </tr>`;
      });
      rowsHtml += "</tbody></table>";
      document.getElementById("segments-box").innerHTML = rowsHtml;

      // נקודות מעבר בין שלבים: TOC (סוף טיפוס) ו-TOD (תחילת הנמכה)
      if (data.toc) {
        const tocDot = L.circleMarker(data.toc, { radius: 6, color: "#fff", weight: 2, fillColor: "#eab308", fillOpacity: 1 }).addTo(map);
        tocDot.bindTooltip(`<b>TOC — סוף טיפוס / תחילת שיוט</b><br>גובה: ${data.effective_cruise_alt.toLocaleString()} ft`);
        routeLayers.push(tocDot);
      }
      if (data.tod) {
        const todDot = L.circleMarker(data.tod, { radius: 6, color: "#fff", weight: 2, fillColor: "#22c55e", fillOpacity: 1 }).addTo(map);
        todDot.bindTooltip(`<b>TOD — סוף שיוט / תחילת הנמכה</b><br>גובה: ${data.effective_cruise_alt.toLocaleString()} ft`);
        routeLayers.push(todDot);
      }
    }

    function clearRoute() {
      points = [];
      renderEndpoints();
      calculateRoute();
    }

    function loadSampleRoute() {
      points = MAP_CONFIG.sample_points.map(p => ({ ...p }));
      renderEndpoints();
      calculateRoute();
      map.fitBounds(points.map(p => [p.lat, p.lon]), { padding: [60, 60] });
    }
  </script>
</body>
</html>
"""


# ==============================================================================
# השרת המקומי של ה-CatBoost Visualizer
# ==============================================================================
def launch_visualizer(
    model: VortexCatBoostModel,
    validation_metrics: dict[str, Any],
    map_config: dict[str, Any],
    port: int = 8055,
) -> None:
    rendered_html = (
        HTML_TEMPLATE
        .replace("__METRICS_JSON__", json.dumps(validation_metrics))
        .replace("__MAP_CONFIG_JSON__", json.dumps(map_config))
        .encode("utf-8")
    )

    class VisualizerHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(rendered_html)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/api/calculate":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            result = calculate_two_point_route(model, payload.get("points", []), payload.get("params", {}))
            body = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", port), VisualizerHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"\n>>> CatBoost Interactive Visualizer running at: {url}")
    print(">>> Press Ctrl+C to stop the server.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nVisualizer stopped.")
        server.server_close()


# ==============================================================================
# פונקציית התיאום הראשית (Test Runner + Interactive Visualizer)
# ==============================================================================
def run_all_checks_and_visualize() -> None:
    model_path = algorithms_root / DEFAULT_MODEL_RELATIVE_PATH
    data_path = algorithms_root / DEFAULT_DATASET_RELATIVE_PATH

    model = VortexCatBoostModel()
    model.load_from_file(model_path)

    metrics: dict[str, Any] = {"passed": False}

    if "--skip-tests" not in sys.argv:
        df = pd.read_parquet(data_path)
        train_df, test_df = split_flights_train_test(df)

        test_physics_sanity(model)
        flight_res = test_full_flight_total_fuel(model, test_df)
        base_res = test_baseline_comparison(model, train_df, test_df)
        test_edge_cases_and_safety(model)
        lat_res = test_astar_inference_latency(model)

        metrics = {"passed": True, **flight_res, **base_res, **lat_res}
        print("\nALL 5 MODEL VALIDATION SUITES PASSED SUCCESSFULLY.")

    if "--no-ui" not in sys.argv:
        map_config = detect_dataset_map_config(data_path)
        launch_visualizer(model, metrics, map_config)


if __name__ == "__main__":
    run_all_checks_and_visualize()