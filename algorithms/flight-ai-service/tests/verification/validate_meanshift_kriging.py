from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "amdar_delta_clustered.csv"
MIN_CLUSTER_SIZE = 2


def loocv_kriging(coords: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    if n < 3:
        return float("nan"), float("nan")

    preds = np.empty(n, dtype=float)
    for i in range(n):
        mask = np.arange(n) != i
        model = OrdinaryKriging()
        model.fit(coords[mask], values[mask])
        pred, _ = model.predict(coords[i])
        preds[i] = float(pred)

    err = preds - values
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return mae, rmse


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing clustered CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded clustered rows: {len(df)}")

    print("\n--- Mean Shift Cluster Sizes (All Rows) ---")
    print(df["cluster"].value_counts().sort_index())

    if "is_outlier" in df.columns:
        outlier_mask = df["is_outlier"].astype(bool)
        print(f"\nOutliers flagged (is_outlier==True): {int(outlier_mask.sum())}")
        df_clean = df.loc[~outlier_mask].copy()
    else:
        print("\nWARNING: 'is_outlier' column missing; using all rows.")
        df_clean = df.copy()

    cluster_counts = df_clean["cluster"].value_counts()
    valid_clusters = cluster_counts[cluster_counts >= MIN_CLUSTER_SIZE].index
    df_anchors_src = df_clean[df_clean["cluster"].isin(valid_clusters)].copy()
    if len(df_anchors_src) < 3:
        df_anchors_src = df_clean.copy()

    anchor_cols = [
        "lat",
        "lon",
        "alt_clamped",
        "delta_temp_c",
        "delta_u_wind",
        "delta_v_wind",
    ]
    anchors_df = (
        df_anchors_src.groupby("cluster", as_index=False)[anchor_cols]
        .mean()
        .sort_values("cluster")
        .reset_index(drop=True)
    )
    anchor_coords = anchors_df[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)

    print(
        f"\nClean rows: {len(df_clean)} | Anchor clusters (size>={MIN_CLUSTER_SIZE}): "
        f"{len(anchors_df)} (3D coords shape: {anchor_coords.shape})"
    )

    print("\n--- Kriging Leave-One-Out CV on Clean Anchors ---")
    targets = [
        ("delta_temp_c", "delta_temp_c"),
        ("delta_u_wind", "delta_u_wind"),
        ("delta_v_wind", "delta_v_wind"),
    ]
    fitted_models: dict[str, OrdinaryKriging] = {}

    for label, col in targets:
        vals = anchors_df[col].to_numpy(dtype=float)
        mae, rmse = loocv_kriging(anchor_coords, vals)
        print(f"  {label:14s} -> MAE={mae:.4f}, RMSE={rmse:.4f}")

        model = OrdinaryKriging()
        model.fit(anchor_coords, vals)
        fitted_models[col] = model

    print("\n--- Kriging Variance vs Distance from Anchor[0] ---")
    offsets = [
        [0.0, 0.0, 0.0],
        [0.2, 0.2, 100.0],
        [1.0, 1.0, 500.0],
        [3.0, 3.0, 1500.0],
    ]
    temp_model = fitted_models["delta_temp_c"]
    for off in offsets:
        pt = anchor_coords[0] + np.array(off, dtype=float)
        pred, var = temp_model.predict(pt)
        print(f"  offset={off} -> delta_temp pred={pred:.4f}, var={var:.6f}")

    # בדיקת שגיאה על מדגם שורות נקיות (עד 200 שורות) מול מודל העוגנים הנקי
    sample_df = df_clean.sample(n=min(200, len(df_clean)), random_state=42)
    sample_coords = sample_df[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)
    print(f"\n--- Clean Row Sample Evaluation (n={len(sample_df)}) ---")
    for label, col in targets:
        y_true = sample_df[col].to_numpy(dtype=float)
        y_pred = np.array(
            [float(fitted_models[col].predict(c)[0]) for c in sample_coords],
            dtype=float,
        )
        err = y_pred - y_true
        print(
            f"  {label:14s} -> MAE={np.mean(np.abs(err)):.4f}, "
            f"RMSE={np.sqrt(np.mean(err**2)):.4f}"
        )


if __name__ == "__main__":
    main()