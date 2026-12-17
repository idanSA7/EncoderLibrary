from __future__ import annotations

import json
from pathlib import Path
import pickle
import re
import time
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer

BASE_DIR = Path(__file__).resolve().parent
AMDAR_CSV = BASE_DIR / "ukmo-metdb_amdars_20260104.csv"
CACHE_PATH = BASE_DIR / "weather_api_upper_cache.json"
OUT_CSV = BASE_DIR / "amdar_delta_clustered.csv"
MODELS_PATH = BASE_DIR / "kriging_models.pkl"

UPPER_API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MISSING_SENTINEL = -9999999.0
MAX_FLIGHT_ALT_M = 12500.0

# Approximate standard atmosphere altitude (m) per pressure level (hPa)
PRESSURE_LEVELS_M: list[tuple[int, float]] = [
    (1000, 110.0),
    (925, 800.0),
    (850, 1500.0),
    (700, 3000.0),
    (600, 4200.0),
    (500, 5600.0),
    (400, 7200.0),
    (300, 9200.0),
    (250, 10400.0),
    (200, 11800.0),
]


def select_pressure_level(alt_m: float) -> int:
  clamped_alt = float(np.clip(alt_m, 0.0, MAX_FLIGHT_ALT_M))
  best_hpa, _ = min(
      PRESSURE_LEVELS_M, key=lambda item: abs(item[1] - clamped_alt)
  )
  return best_hpa


def build_upper_hourly_vars() -> str:
  vars_list: list[str] = []
  for hpa, _ in PRESSURE_LEVELS_M:
    vars_list.append(f"temperature_{hpa}hPa")
    vars_list.append(f"wind_speed_{hpa}hPa")
    vars_list.append(f"wind_direction_{hpa}hPa")
  return ",".join(vars_list)


UPPER_HOURLY_VARS = build_upper_hourly_vars()


def load_amdar_rows(csv_path: Path, nrows: int = 2000) -> pd.DataFrame:
  data_marker_idx = None
  col_names: dict[str, str] = {}

  with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
    lines = [f.readline().strip() for _ in range(250)]

  for idx, line in enumerate(lines):
    low = line.lower()
    if low == "data" or low.startswith("data,"):
      data_marker_idx = idx
      break
    m = re.match(r"^long_name,(\d+),([^,]+)", line)
    if m:
      col_names[m.group(1)] = m.group(2).strip().lower()

  if data_marker_idx is None:
    raise ValueError("Could not find 'data' marker line in AMDAR CSV.")

  raw_df = pd.read_csv(
      csv_path, skiprows=data_marker_idx + 1, nrows=nrows, dtype=str
  )

  role_to_col: dict[str, str] = {}
  for col_id, long_name in col_names.items():
    if col_id not in raw_df.columns:
      continue
    if "lat" in long_name and "lat" not in role_to_col:
      role_to_col["lat"] = col_id
    elif "lon" in long_name and "lon" not in role_to_col:
      role_to_col["lon"] = col_id
    elif "alt" in long_name or "height" in long_name:
      role_to_col.setdefault("alt", col_id)
    elif "temp" in long_name or "air_temperature" in long_name:
      role_to_col.setdefault("temp", col_id)
    elif "wind_speed" in long_name or "wind speed" in long_name:
      role_to_col.setdefault("wind_speed", col_id)
    elif "wind_dir" in long_name or "wind direction" in long_name:
      role_to_col.setdefault("wind_dir", col_id)
    elif "time" in long_name or "date" in long_name:
      role_to_col.setdefault("timestamp", col_id)

  required = ["lat", "lon", "alt", "temp", "wind_speed", "wind_dir"]
  missing = [r for r in required if r not in role_to_col]
  if missing:
    raise ValueError(
        f"Missing mapped columns {missing}. Detected long_names: {col_names}"
    )

  out = pd.DataFrame()
  for role, col_id in role_to_col.items():
    if role == "timestamp":
      out["timestamp"] = pd.to_datetime(
          raw_df[col_id], utc=True, errors="coerce"
      )
    else:
      out[role] = pd.to_numeric(raw_df[col_id], errors="coerce")

  if out["temp"].median(skipna=True) > 150:
    out["temp_c"] = out["temp"] - 273.15
  else:
    out["temp_c"] = out["temp"]

  for col in ["lat", "lon", "alt", "temp_c", "wind_speed", "wind_dir"]:
    out.loc[out[col] <= MISSING_SENTINEL + 1, col] = np.nan

  out = out.loc[
      out["lat"].between(-90.0, 90.0)
      & out["lon"].between(-180.0, 180.0)
      & out["wind_speed"].ge(0.0)
  ].copy()

  if "timestamp" not in out.columns or out["timestamp"].isna().all():
    out["timestamp"] = pd.Timestamp("2026-01-04T00:00:00Z")

  check_cols = [
      "lat",
      "lon",
      "alt",
      "temp_c",
      "wind_speed",
      "wind_dir",
      "timestamp",
  ]
  out = out.dropna(subset=check_cols)
  out["alt_clamped"] = np.clip(out["alt"], 0.0, MAX_FLIGHT_ALT_M)
  out["pressure_hpa"] = out["alt_clamped"].apply(
      lambda a: select_pressure_level(float(a))
  )

  rad = np.deg2rad(out["wind_dir"])
  out["u_wind"] = -out["wind_speed"] * np.sin(rad)
  out["v_wind"] = -out["wind_speed"] * np.cos(rad)

  return out.reset_index(drop=True)


def fetch_upper_hourly_api(
    lat: float,
    lon: float,
    date_str: str,
    cache: dict,
    cache_path: Path | None = None,
) -> dict:
  lat_r = round(lat, 2)
  lon_r = round(lon, 2)
  cache_key = f"upper_{lat_r}_{lon_r}_{date_str}"
  if cache_key in cache:
    return cache[cache_key]

  params = urllib.parse.urlencode({
      "latitude": lat_r,
      "longitude": lon_r,
      "start_date": date_str,
      "end_date": date_str,
      "hourly": UPPER_HOURLY_VARS,
      "wind_speed_unit": "ms",
      "timezone": "UTC",
  })
  url = f"{UPPER_API_URL}?{params}"

  for attempt in range(3):
    try:
      with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
      hourly = data.get("hourly", {})
      times = hourly.get("time", [])
      by_hour: dict[str, dict[str, dict]] = {}

      for i, t in enumerate(times):
        hour_key = t[:13]
        levels_map: dict[str, dict] = {}
        for hpa, _ in PRESSURE_LEVELS_M:
          temp_arr = hourly.get(f"temperature_{hpa}hPa", [])
          spd_arr = hourly.get(f"wind_speed_{hpa}hPa", [])
          dir_arr = hourly.get(f"wind_direction_{hpa}hPa", [])
          levels_map[str(hpa)] = {
              "temp_c": temp_arr[i] if i < len(temp_arr) else None,
              "wind_speed": spd_arr[i] if i < len(spd_arr) else None,
              "wind_dir": dir_arr[i] if i < len(dir_arr) else None,
          }
        by_hour[hour_key] = levels_map

      cache[cache_key] = by_hour
      if cache_path is not None:
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
      time.sleep(0.5)
      return by_hour
    except Exception as exc:
      if attempt == 2:
        print(f"API skip ({cache_key}): {exc}", flush=True)
        cache[cache_key] = {}
        return {}
      time.sleep(1.5 * (attempt + 1))

  return {}


def attach_deltas(
    df: pd.DataFrame, cache: dict, cache_path: Path | None = None
) -> pd.DataFrame:
  api_temp, api_spd, api_dir = [], [], []
  total = len(df)

  for idx, row in enumerate(df.itertuples(index=False), start=1):
    date_str = row.timestamp.strftime("%Y-%m-%d")
    hour_key = row.timestamp.strftime("%Y-%m-%dT%H")
    hpa_key = str(int(row.pressure_hpa))

    hourly_map = fetch_upper_hourly_api(
        float(row.lat), float(row.lon), date_str, cache, cache_path=cache_path
    )
    pt = hourly_map.get(hour_key, {}).get(hpa_key, {})
    api_temp.append(pt.get("temp_c", np.nan))
    api_spd.append(pt.get("wind_speed", np.nan))
    api_dir.append(pt.get("wind_dir", np.nan))

    if idx % 25 == 0 or idx == total:
      print(f"Progress: {idx}/{total} | cache size: {len(cache)}", flush=True)

  out = df.copy()
  out["api_temp_c"] = pd.to_numeric(api_temp, errors="coerce")
  out["api_wind_speed"] = pd.to_numeric(api_spd, errors="coerce")
  out["api_wind_dir"] = pd.to_numeric(api_dir, errors="coerce")

  rad = np.deg2rad(out["api_wind_dir"])
  out["api_u_wind"] = -out["api_wind_speed"] * np.sin(rad)
  out["api_v_wind"] = -out["api_wind_speed"] * np.cos(rad)

  out["delta_temp_c"] = out["temp_c"] - out["api_temp_c"]
  out["delta_u_wind"] = out["u_wind"] - out["api_u_wind"]
  out["delta_v_wind"] = out["v_wind"] - out["api_v_wind"]

  return out.dropna(
      subset=["delta_temp_c", "delta_u_wind", "delta_v_wind"]
  ).reset_index(drop=True)


def main() -> None:
  df = load_amdar_rows(AMDAR_CSV, nrows=2000)

  cache = (
      json.loads(CACHE_PATH.read_text(encoding="utf-8"))
      if CACHE_PATH.exists()
      else {}
  )
  df_delta = attach_deltas(df, cache, cache_path=CACHE_PATH)
  CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

  if len(df_delta) < 2:
    raise RuntimeError(
        "Not enough valid rows with API delta to run Mean Shift and Kriging."
    )

  feature_cols = [
      "lat",
      "lon",
      "alt_clamped",
      "temp_c",
      "u_wind",
      "v_wind",
      "delta_temp_c",
      "delta_u_wind",
      "delta_v_wind",
  ]
  X = df_delta[feature_cols].to_numpy(dtype=float)

  clusterer = FlightMeanShiftClusterer()
  labels = clusterer.fit_predict(X)
  df_delta["cluster"] = labels

  centers = getattr(clusterer, "cluster_centers_", None)
  if centers is None or len(centers) == 0:
    centers_df = df_delta.groupby("cluster", as_index=False)[
        feature_cols
    ].mean()
  else:
    centers_df = pd.DataFrame(centers, columns=feature_cols)

  anchor_coords = centers_df[["lat", "lon", "alt_clamped"]].to_numpy(
      dtype=float
  )

  kriging_temp = OrdinaryKriging()
  kriging_temp.fit(
      anchor_coords, centers_df["delta_temp_c"].to_numpy(dtype=float)
  )

  kriging_u = OrdinaryKriging()
  kriging_u.fit(anchor_coords, centers_df["delta_u_wind"].to_numpy(dtype=float))

  kriging_v = OrdinaryKriging()
  kriging_v.fit(anchor_coords, centers_df["delta_v_wind"].to_numpy(dtype=float))

  df_delta.to_csv(OUT_CSV, index=False)

  models_bundle = {
      "feature_cols": feature_cols,
      "anchor_coords": anchor_coords,
      "cluster_centers": centers_df,
      "kriging_temp": kriging_temp,
      "kriging_u": kriging_u,
      "kriging_v": kriging_v,
      "max_flight_alt_m": MAX_FLIGHT_ALT_M,
  }
  with open(MODELS_PATH, "wb") as f:
    pickle.dump(models_bundle, f)

  print(
      f"Valid rows with delta: {len(df_delta)} | Anchors: {len(anchor_coords)}",
      flush=True,
  )
  print(f"Saved dataset to: {OUT_CSV}", flush=True)
  print(f"Saved fitted Kriging models to: {MODELS_PATH}", flush=True)

  shifted_coord = anchor_coords[0] + np.array([0.2, 0.2, 100.0])
  s_dt, s_var_t = kriging_temp.predict(shifted_coord)
  s_du, s_var_u = kriging_u.predict(shifted_coord)
  s_dv, s_var_v = kriging_v.predict(shifted_coord)

  print(f"Shifted Kriging @ {shifted_coord.tolist()}:", flush=True)
  print(f"  delta_temp_c -> pred={s_dt:.4f}, var={s_var_t:.6f}", flush=True)
  print(f"  delta_u_wind -> pred={s_du:.4f}, var={s_var_u:.6f}", flush=True)
  print(f"  delta_v_wind -> pred={s_dv:.4f}, var={s_var_v:.6f}", flush=True)


if __name__ == "__main__":
  main()