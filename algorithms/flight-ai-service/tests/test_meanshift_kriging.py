import sys
from pathlib import Path

# הוספת תיקיית השורש של השירות ל-sys.path כדי שהייבוא של app יעבוד מכל מקום
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np

from app.core.kriging.config import KrigingConfig
from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.mean_shift.config import MeanShiftConfig


def generate_flight_data() -> np.ndarray:
    """מייצר דגימות טיסה סינתטיות בנות 8 ממדים: [Lat, Lon, Alt, Temp, Pressure, Wind, Humidity, Delta]."""
    np.random.seed(42)
    c1 = np.array([32.10, 34.80, 500, 25.0, 1013, 5.0, 60, 1.2]) + np.random.randn(25, 8) * [
        0.03, 0.03, 15, 0.5, 1.0, 0.5, 2.0, 0.15
    ]
    c2 = np.array([31.50, 34.70, 1200, 16.0, 890, 14.0, 40, 4.5]) + np.random.randn(25, 8) * [
        0.03, 0.03, 20, 0.6, 1.2, 0.8, 2.5, 0.2
    ]
    c3 = np.array([32.85, 35.20, 200, 29.0, 1020, 2.0, 85, 2.8]) + np.random.randn(25, 8) * [
        0.04, 0.04, 10, 0.4, 0.8, 0.3, 1.5, 0.18
    ]
    noise = np.array([
        [33.30, 35.60, 800, 12.0, 950, 22.0, 25, 8.5],
        [31.80, 35.10, 650, 22.0, 990, 8.0, 50, 3.1],
    ])
    return np.vstack([c1, c2, c3, noise])


def run_integration_test() -> None:
    print("=== 1. Generating Synthetic Flight Telemetry Data ===")
    raw_data = generate_flight_data()
    print(f"Total samples: {raw_data.shape[0]}, Features per sample: {raw_data.shape[1]}")

    print("\n=== 2. Running MeanShift Clustering ===")
    ms_config = MeanShiftConfig(bandwidth=0.85, max_iterations=300, cluster_merge_threshold=0.5)
    clusterer = FlightMeanShiftClusterer(config=ms_config)
    labels = clusterer.fit_predict(raw_data)

    anchor_points = clusterer.cluster_centers_
    unique_labels, counts = np.unique(labels, return_counts=True)

    print(f"Labels shape: {labels.shape}")
    print(f"Cluster distribution (label -> count): {dict(zip(unique_labels.tolist(), counts.tolist()))}")
    print(f"Extracted anchor points count: {len(anchor_points)}")

    for idx, ap in enumerate(anchor_points, start=1):
        lat, lon, alt, _, _, _, _, delta = ap
        print(f"  Anchor #{idx}: Lat={lat:.4f}, Lon={lon:.4f}, Alt={alt:.1f}m, Delta={delta:.4f}")

    assert len(anchor_points) > 0, "Expected at least one cluster center / anchor point"

    print("\n=== 3. Fitting OrdinaryKriging on Anchor Points ===")
    known_coords = anchor_points[:, :3]   # [Lat, Lon, Alt]
    known_deltas = anchor_points[:, 7]   # Delta error

    kriging_config = KrigingConfig(
        default_range_a=40.0,
        default_sill_c=0.5,
        min_variance_floor=1e-4,
    )
    kriging = OrdinaryKriging(config=kriging_config)
    kriging.fit(known_coords, known_deltas)
    assert kriging.is_fitted, "OrdinaryKriging model should be fitted"
    print(f"Kriging fitted successfully. Estimated sill: {kriging._sill:.6f}")

    print("\n=== 4. Testing Kriging Predictions ===")
    # בדיקה בנקודת עוגן ראשונה
    pred_anchor_0, var_anchor_0 = kriging.predict(known_coords[0])
    print(
        f"Anchor #1 -> Actual Delta: {known_deltas[0]:.4f} | "
        f"Predicted: {pred_anchor_0:.4f} | Variance: {var_anchor_0:.6f}"
    )

    # בדיקה בנקודת ביניים (ממוצע הקואורדינטות של העוגנים)
    mid_coord = np.mean(known_coords, axis=0)
    pred_mid, var_mid = kriging.predict(mid_coord)
    print(
        f"Midpoint ({mid_coord[0]:.4f}, {mid_coord[1]:.4f}, {mid_coord[2]:.1f}m) -> "
        f"Predicted Delta: {pred_mid:.4f} | Variance: {var_mid:.6f}"
    )

    # בדיקה על כמה נקודות בגריד
    test_targets = np.array([
        [32.10, 34.80, float(mid_coord[2])],
        [31.50, 34.70, float(mid_coord[2])],
        [32.85, 35.20, float(mid_coord[2])],
    ])
    for i, target in enumerate(test_targets, start=1):
        pred_val, var_val = kriging.predict(target)
        assert np.isfinite(pred_val) and np.isfinite(var_val), "Prediction must be finite"
        print(
            f"  Target #{i} ({target[0]:.2f}, {target[1]:.2f}, {target[2]:.1f}m) -> "
            f"Delta={pred_val:.4f}, Var={var_val:.6f}"
        )

    print("\n=== Integration test completed successfully! ===")


if __name__ == "__main__":
    run_integration_test()