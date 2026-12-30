from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging

SERVICE_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = SERVICE_ROOT / "data" / "artifacts" / "amdar_delta_clustered.csv"
MIN_CLUSTER_SIZE = 2

TARGETS = [
    ("delta_temp_c", "delta_temp_c"),
    ("delta_u_wind", "delta_u_wind"),
    ("delta_v_wind", "delta_v_wind"),
]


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


def filter_clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "is_outlier" in df.columns:
        outlier_mask = df["is_outlier"].astype(bool)
        print(f"\nOutliers flagged (is_outlier==True): {int(outlier_mask.sum())}")
        return df.loc[~outlier_mask].copy()
    print("\nWARNING: 'is_outlier' column missing; using all rows.")
    return df.copy()


def build_anchors(df_clean: pd.DataFrame, min_cluster_size: int) -> pd.DataFrame:
    cluster_counts = df_clean["cluster"].value_counts()
    valid_clusters = cluster_counts[cluster_counts >= min_cluster_size].index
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
    return (
        df_anchors_src.groupby("cluster", as_index=False)[anchor_cols]
        .mean()
        .sort_values("cluster")
        .reset_index(drop=True)
    )


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing clustered CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded clustered rows: {len(df)}")

    print("\n--- Mean Shift Cluster Sizes (All Rows) ---")
    print(df["cluster"].value_counts().sort_index())

    df_clean = filter_clean_rows(df)
    anchors_df = build_anchors(df_clean, MIN_CLUSTER_SIZE)
    anchor_coords = anchors_df[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)

    print(
        f"\nClean rows: {len(df_clean)} | Anchor clusters (size>={MIN_CLUSTER_SIZE}): "
        f"{len(anchors_df)} (3D coords shape: {anchor_coords.shape})"
    )

    print("\n--- Kriging Leave-One-Out CV on Clean Anchors ---")
    fitted_models: dict[str, OrdinaryKriging] = {}

    for label, col in TARGETS:
        vals = anchors_df[col].to_numpy(dtype=float)
        mae, rmse = loocv_kriging(anchor_coords, vals)
        print(f"  {label:14s} -> MAE={mae:.4f}, RMSE={rmse:.4f}")

        if len(anchor_coords) >= 2:
            model = OrdinaryKriging()
            model.fit(anchor_coords, vals)
            fitted_models[col] = model

    if "delta_temp_c" in fitted_models and len(anchor_coords) > 0:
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

    if len(fitted_models) == len(TARGETS) and len(df_clean) > 0:
        sample_df = df_clean.sample(n=min(200, len(df_clean)), random_state=42)
        sample_coords = sample_df[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)
        print(f"\n--- Clean Row Sample Evaluation (n={len(sample_df)}) ---")
        for label, col in TARGETS:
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