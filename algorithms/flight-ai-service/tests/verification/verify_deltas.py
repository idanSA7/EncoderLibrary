from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = SERVICE_ROOT / "data" / "artifacts"
CLUSTERED_CSV = ARTIFACTS_DIR / "amdar_delta_clustered.csv"

DELTA_COLS = ["delta_temp_c", "delta_u_wind", "delta_v_wind"]
SAMPLE_COLS = [
    "timestamp",
    "lat",
    "lon",
    "alt",
    "temp_c",
    "api_temp_c",
    "delta_temp_c",
    "u_wind",
    "api_u_wind",
    "delta_u_wind",
    "v_wind",
    "api_v_wind",
    "delta_v_wind",
]


def main() -> None:
  if not CLUSTERED_CSV.exists():
    raise FileNotFoundError(
        f"Missing {CLUSTERED_CSV}. Run run_delta_meanshift_kriging.py first."
    )

  df = pd.read_csv(CLUSTERED_CSV)
  print(f"Loaded rows: {len(df)}", flush=True)

  missing_cols = [c for c in DELTA_COLS if c not in df.columns]
  if missing_cols:
    raise ValueError(f"Missing delta columns in CSV: {missing_cols}")

  print("\n--- Delta Summary Stats ---", flush=True)
  print(df[DELTA_COLS].describe().round(4).to_string(), flush=True)

  print("\n--- Potential Outliers (|z| > 3) ---", flush=True)
  for col in DELTA_COLS:
    s = df[col].astype(float)
    std = s.std(ddof=1)
    if std == 0 or np.isnan(std):
      print(f"  {col}: std is 0 or NaN", flush=True)
      continue
    z = (s - s.mean()) / std
    outlier_cols = [c for c in ["timestamp", "lat", "lon", "alt"] if c in df.columns] + [col]
    outliers = df.loc[z.abs() > 3.0, outlier_cols]
    print(f"  {col}: {len(outliers)} rows with |z| > 3", flush=True)
    if len(outliers) > 0:
      print(outliers.head(5).to_string(index=False), flush=True)

  if "alt" in df.columns:
    print("\n--- Altitude Distribution (meters) ---", flush=True)
    print(df["alt"].describe().round(1).to_string(), flush=True)

  available_sample_cols = [c for c in SAMPLE_COLS if c in df.columns]
  print("\n--- First 8 Rows (AMDAR vs API vs Delta) ---", flush=True)
  print(
      df[available_sample_cols].head(8).round(3).to_string(index=False),
      flush=True,
  )


if __name__ == "__main__":
  main()