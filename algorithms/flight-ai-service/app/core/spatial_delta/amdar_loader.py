from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd

from app.core.spatial_delta.open_meteo_client import (
    MAX_FLIGHT_ALT_M,
    select_pressure_level,
)

MISSING_SENTINEL = -9999999.0
REQUIRED_ROLES = ["lat", "lon", "alt", "temp", "wind_speed", "wind_dir"]
HIGH_ALT_TEMP_THRESHOLD_M = 8000.0
HIGH_ALT_MAX_TEMP_C = -15.0
CONUS_LAT_RANGE = (24.0, 50.0)
CONUS_LON_RANGE = (-125.0, -66.0)


class AmdarCsvLoader:
    """קריאת קובץ AMDAR, מיפוי עמודות, ניקוי יחידות ומיפוי לחץ."""

    # מאתחל את ה-loader עם מגבלת הגובה המרבית לטיסה וסינון גיאוגרפי אופציונלי
    def __init__(
        self,
        max_flight_alt_m: float = MAX_FLIGHT_ALT_M,
        region_filter: str | None = None,
    ) -> None:
        self.max_flight_alt_m = max_flight_alt_m
        self.region_filter = region_filter

    # סורק את ה-header של ה-CSV, אוסף שמות עמודות ומחזיר את שורת תחילת הנתונים
    @staticmethod
    def _scan_header(csv_path: Path) -> tuple[int, dict[str, str]]:
        col_names: dict[str, str] = {}
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            for idx, raw_line in enumerate(f):
                line = raw_line.strip()
                low = line.lower()
                # שורת data מסמנת את סוף ה-header ותחילת שורות המדידה
                if low == "data" or low.startswith("data,"):
                    return idx, col_names
                m = re.match(r"^long_name,(\d+),([^,]+)", line)
                if m:
                    col_names[m.group(1)] = m.group(2).strip().lower()
        raise ValueError("Could not find 'data' marker line in AMDAR CSV.")

    # ממפה את השדות המטאורולוגיים הנדרשים למזהי העמודות שזוהו ב-CSV
    @staticmethod
    def _map_roles(raw_df: pd.DataFrame, col_names: dict[str, str]) -> dict[str, str]:
        role_to_col: dict[str, str] = {}
        for col_id, name in col_names.items():
            if col_id not in raw_df.columns:
                continue
            if "lat" in name:
                role_to_col.setdefault("lat", col_id)
            elif "lon" in name:
                role_to_col.setdefault("lon", col_id)
            elif "alt" in name or "height" in name:
                role_to_col.setdefault("alt", col_id)
            # מונעים לכידה של עמודות דיוק חיישן (precision) במקום טמפרטורה
            elif "air_temperature" in name and "precision" not in name:
                role_to_col["temp"] = col_id
            elif "temp" in name and "precision" not in name:
                role_to_col.setdefault("temp", col_id)
            elif "wind_speed" in name or "wind speed" in name:
                role_to_col.setdefault("wind_speed", col_id)
            elif "wind_dir" in name or "wind direction" in name:
                role_to_col.setdefault("wind_dir", col_id)
        missing = [r for r in REQUIRED_ROLES if r not in role_to_col]
        if missing:
            raise ValueError(f"Missing mapped columns {missing}. Detected: {col_names}")
        return role_to_col

    # בונה Series של חותמות זמן UTC מעמודות 1..6 אם הן קיימות ותקינות
    @staticmethod
    def _build_timestamp(raw_df: pd.DataFrame) -> pd.Series | None:
        cols = ["1", "2", "3", "4", "5", "6"]
        if not all(c in raw_df.columns for c in cols):
            return None
        t_df = raw_df[cols].apply(pd.to_numeric, errors="coerce").rename(
            columns={
                "1": "year", "2": "month", "3": "day",
                "4": "hour", "5": "minute", "6": "second",
            }
        )
        # שניות שליליות/חסרות מוחלפות ב-0 כדי ש-to_datetime לא ייכשל
        t_df["second"] = t_df["second"].where(t_df["second"] >= 0, 0)
        parsed = pd.to_datetime(t_df, utc=True, errors="coerce")
        return parsed if parsed.notna().any() else None

    # קורא את הקובץ, מנקה ערכים חסרים ויחידות, ומחזיר DataFrame מוכן לחישוב דלתא
    def load(self, csv_path: Path, nrows: int = 2000) -> pd.DataFrame:
        marker_idx, col_names = self._scan_header(csv_path)
        raw_df = pd.read_csv(csv_path, skiprows=marker_idx + 1, nrows=nrows, dtype=str)
        if {"1", "2", "3"}.issubset(raw_df.columns):
            # מסיר שורות כותרת משנה כפולות אם מופיעות בתוך הטבלה
            hdr = raw_df["1"].str.strip().eq("1") & raw_df["2"].str.strip().eq("2") & raw_df["3"].str.strip().eq("3")
            raw_df = raw_df.loc[~hdr].copy()

        role_to_col = self._map_roles(raw_df, col_names)
        out = pd.DataFrame({
            role: pd.to_numeric(raw_df[col_id], errors="coerce")
            for role, col_id in role_to_col.items()
        })

        ts = self._build_timestamp(raw_df)
        if ts is not None:
            out["timestamp"] = ts
        else:
            # גיבוי קבוע אם אין עמודות זמן תקינות בקובץ
            out["timestamp"] = pd.Timestamp("2026-01-04T00:00:00Z")
            print("WARNING: Timestamp fallback active (2026-01-04T00:00:00Z).", flush=True)

        # המרת ערכי חסר מיוחדים (sentinel) ל-NaN
        for col in REQUIRED_ROLES:
            out.loc[out[col] <= MISSING_SENTINEL + 1, col] = np.nan

        # זיהוי אוטומטי של קלווין לפי החציון והמרה לצלזיוס
        median_t = out["temp"].median(skipna=True)
        out["temp_c"] = out["temp"] - 273.15 if pd.notna(median_t) and median_t > 150.0 else out["temp"]

        # סינון טווחים פיזיקליים והסרת שורות חסרות
        out = out.loc[
            out["lat"].between(-90.0, 90.0) & out["lon"].between(-180.0, 180.0) & out["wind_speed"].ge(0.0)
        ].dropna(subset=[*REQUIRED_ROLES, "temp_c", "timestamp"]).copy()

        # סינון גיאוגרפי אופציונלי לארצות הברית (CONUS)
        if self.region_filter == "conus":
            before_region = len(out)
            out = out.loc[
                out["lat"].between(*CONUS_LAT_RANGE) & out["lon"].between(*CONUS_LON_RANGE)
            ].copy()
            print(
                f"INFO: Filtered AMDAR rows to CONUS: {len(out)}/{before_region} kept.",
                flush=True,
            )

        # סינון חריגי טמפרטורה לא פיזיקליים בגובה שיוט (כמו 259 השורות שזוהו ב-AMDAR)
        invalid_high_alt_temp = (
            out["alt"].gt(HIGH_ALT_TEMP_THRESHOLD_M) & out["temp_c"].gt(HIGH_ALT_MAX_TEMP_C)
        )
        dropped_high_alt = int(invalid_high_alt_temp.sum())
        if dropped_high_alt > 0:
            out = out.loc[~invalid_high_alt_temp].copy()
            print(
                f"INFO: Filtered {dropped_high_alt} high-altitude AMDAR rows "
                f"(alt > {HIGH_ALT_TEMP_THRESHOLD_M}m & temp_c > {HIGH_ALT_MAX_TEMP_C}C).",
                flush=True,
            )

        # הגבלת גובה ומיפוי לשכבת לחץ (hPa) עבור Open-Meteo
        out["alt_clamped"] = np.clip(out["alt"], 0.0, self.max_flight_alt_m)
        out["pressure_hpa"] = out["alt_clamped"].apply(
            lambda a: select_pressure_level(float(a), self.max_flight_alt_m)
        )
        # המרת כיוון ומהירות רוח לרכיבים (u, v) כדי למנוע קפיצות ב-360°
        rad = np.deg2rad(out["wind_dir"])
        out["u_wind"] = -out["wind_speed"] * np.sin(rad)
        out["v_wind"] = -out["wind_speed"] * np.cos(rad)
        return out.reset_index(drop=True)