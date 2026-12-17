from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer

BASE_DIR = Path(__file__).resolve().parent
CLUSTERED_CSV = BASE_DIR / "amdar_delta_clustered.csv"

FEATURE_COLS = [
    "lat",
    "lon",
    "alt",
    "temp_c",
    "u_wind",
    "v_wind",
    "delta_temp_c",
    "delta_u_wind",
    "delta_v_wind",
]
TARGET_COLS = ["delta_temp_c", "delta_u_wind", "delta_v_wind"]


def evaluate_loocv_on_anchors(
    coords: np.ndarray, values: np.ndarray
) -> tuple[float, float]:
  n = len(coords)
  if n < 3:
    return float("nan"), float("nan")

  preds = np.zeros(n, dtype=float)
  for i in range(n):
    train_x = np.delete(coords, i, axis=0)
    train_y = np.delete(values, i, axis=0)
    model = OrdinaryKriging()
    model.fit(train_x, train_y)
    pred_i, _ = model.predict(coords[i])
    preds[i] = float(pred_i)

  err = preds - values
  mae = float(np.mean(np.abs(err)))
  rmse = float(np.sqrt(np.mean(err**2)))
  return mae, rmse


def main() -> None:
  if not CLUSTERED_CSV.exists():
    raise FileNotFoundError(
        f"Missing {CLUSTERED_CSV}. Run run_delta_meanshift_kriging.py first."
    )

  df = pd.read_csv(CLUSTERED_CSV)
  print(f"Loaded clustered rows: {len(df)}", flush=True)

  missing_feats = [c for c in FEATURE_COLS if c not in df.columns]
  if missing_feats:
    raise ValueError(f"Missing feature columns: {missing_feats}")

  X = df[FEATURE_COLS].to_numpy(dtype=float)
  clusterer = FlightMeanShiftClusterer()
  labels = clusterer.fit_predict(X)

  label_series = pd.Series(labels)
  print("\n--- Mean Shift Cluster Sizes ---", flush=True)
  print(
      label_series.value_counts().sort_index().to_string(),
      flush=True,
  )

  centers = getattr(clusterer, "cluster_centers_", None)
  if centers is None or len(centers) == 0:
    centers_df = df.assign(_cluster=labels).groupby(
        "_cluster", as_index=False
    )[FEATURE_COLS].mean()
  else:
    centers_df = pd.DataFrame(centers, columns=FEATURE_COLS)

  anchor_coords = centers_df[["lat", "lon", "alt"]].to_numpy(dtype=float)
  print(
      f"\nAnchor points count: {len(anchor_coords)} (3D coords shape:"
      f" {anchor_coords.shape})",
      flush=True,
  )

  print("\n--- Kriging Leave-One-Out CV on Anchors ---", flush=True)
  for col in TARGET_COLS:
    y_vals = centers_df[col].to_numpy(dtype=float)
    mae, rmse = evaluate_loocv_on_anchors(anchor_coords, y_vals)
    print(f"  {col:14s} -> MAE={mae:.4f}, RMSE={rmse:.4f}", flush=True)

  print("\n--- Kriging Variance vs Distance from Anchor[0] ---", flush=True)
  model_temp = OrdinaryKriging()
  model_temp.fit(
      anchor_coords, centers_df["delta_temp_c"].to_numpy(dtype=float)
  )

  offsets = [
      np.array([0.0, 0.0, 0.0]),
      np.array([0.2, 0.2, 100.0]),
      np.array([1.0, 1.0, 500.0]),
      np.array([3.0, 3.0, 1500.0]),
  ]
  for off in offsets:
    pt = anchor_coords[0] + off
    pred, var = model_temp.predict(pt)
    print(
        f"  offset={off.tolist()} -> delta_temp pred={float(pred):.4f},"
        f" var={float(var):.6f}",
        flush=True,
    )


if __name__ == "__main__":
  main()