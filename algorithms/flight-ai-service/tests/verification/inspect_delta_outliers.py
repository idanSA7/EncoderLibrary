from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "amdar_delta_clustered.csv"
CACHE_PATH = BASE_DIR / "weather_api_upper_cache.json"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded rows: {len(df)}")
    print("Columns:", list(df.columns))

    # 1. חריגי טמפרטורה קיצוניים
    temp_outliers = df[df["delta_temp_c"].abs() > 30].copy()
    print(f"\n=== |delta_temp_c| > 30 : {len(temp_outliers)} rows ===")
    if len(temp_outliers) > 0:
        cols = [
            c
            for c in [
                "timestamp",
                "lat",
                "lon",
                "alt",
                "alt_clamped",
                "pressure_hpa",
                "cluster",
                "temp_c",
                "api_temp_c",
                "delta_temp_c",
            ]
            if c in df.columns
        ]
        print(temp_outliers[cols].head(30).to_string(index=False))
        if "pressure_hpa" in df.columns:
            print("\nTemp outliers by pressure_hpa:")
            print(temp_outliers["pressure_hpa"].value_counts(dropna=False))
        if "cluster" in df.columns:
            print("\nTemp outliers by cluster:")
            print(temp_outliers["cluster"].value_counts(dropna=False))

    # 2. חריגי רוח קיצוניים
    wind_outliers = df[
        (df["delta_u_wind"].abs() > 25) | (df["delta_v_wind"].abs() > 25)
    ].copy()
    print(f"\n=== |delta_u| > 25 or |delta_v| > 25 : {len(wind_outliers)} rows ===")
    if len(wind_outliers) > 0:
        cols = [
            c
            for c in [
                "timestamp",
                "lat",
                "lon",
                "alt",
                "pressure_hpa",
                "cluster",
                "delta_u_wind",
                "delta_v_wind",
            ]
            if c in df.columns
        ]
        print(wind_outliers[cols].head(20).to_string(index=False))

    # 3. בדיקת שפיות מול הקאש על 5 שורות תקינות
    if not CACHE_PATH.exists():
        print(f"\nCache not found at {CACHE_PATH}, skipping cache check.")
        return

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    print("\n=== Cache Sanity Check (first 5 rows) ===")
    checked = 0
    for _, row in df.iterrows():
        ts = pd.Timestamp(row["timestamp"]).tz_convert("UTC")
        date_str = ts.strftime("%Y-%m-%d")
        hour_key = ts.strftime("%Y-%m-%dT%H")
        lat_r = round(float(row["lat"]), 2)
        lon_r = round(float(row["lon"]), 2)
        cache_key = f"upper_{lat_r}_{lon_r}_{date_str}"

        entry = cache.get(cache_key)
        if not isinstance(entry, dict):
            continue

        hpa_key = (
            str(int(row["pressure_hpa"]))
            if "pressure_hpa" in df.columns and pd.notna(row["pressure_hpa"])
            else None
        )
        pt = entry.get(hour_key, {}).get(hpa_key, {}) if hpa_key else {}
        cache_temp = pt.get("temp_c")

        print(
            f"key={cache_key} hour={hour_key} hpa={hpa_key} | "
            f"csv_api_temp={row.get('api_temp_c')} vs cache_temp={cache_temp}"
        )
        checked += 1
        if checked >= 5:
            break

    # 4. סיכום מהיר אחרי סינון חריגים (בדיקה בלבד, לא שומר לקובץ)
    clean = df[
        (df["delta_temp_c"].abs() <= 30)
        & (df["delta_u_wind"].abs() <= 25)
        & (df["delta_v_wind"].abs() <= 25)
    ]
    print(f"\n=== Quick Clean Subset ({len(clean)}/{len(df)} rows) ===")
    for col in ["delta_temp_c", "delta_u_wind", "delta_v_wind"]:
        s = clean[col]
        print(
            f"{col}: mean={s.mean():.3f}, std={s.std():.3f}, "
            f"min={s.min():.3f}, max={s.max():.3f}"
        )


if __name__ == "__main__":
    main()