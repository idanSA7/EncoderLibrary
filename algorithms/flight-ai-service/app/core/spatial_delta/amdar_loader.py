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


class AmdarCsvLoader:
    """קריאת קובץ AMDAR, מיפוי עמודות, ניקוי יחידות ומיפוי לחץ."""

    def __init__(self, max_flight_alt_m: float = MAX_FLIGHT_ALT_M) -> None:
        self.max_flight_alt_m = max_flight_alt_m

    @staticmethod
    def _scan_header(csv_path: Path) -> tuple[int, dict[str, str]]:
        col_names: dict[str, str] = {}
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            for idx, raw_line in enumerate(f):
                line = raw_line.strip()
                low = line.lower()
                if low == "data" or low.startswith("data,"):
                    return idx, col_names
                m = re.match(r"^long_name,(\d+),([^,]+)", line)
                if m:
                    col_names[m.group(1)] = m.group(2).strip().lower()
        raise ValueError("Could not find 'data' marker line in AMDAR CSV.")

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
        t_df["second"] = t_df["second"].where(t_df["second"] >= 0, 0)
        parsed = pd.to_datetime(t_df, utc=True, errors="coerce")
        return parsed if parsed.notna().any() else None

    def load(self, csv_path: Path, nrows: int = 2000) -> pd.DataFrame:
        marker_idx, col_names = self._scan_header(csv_path)
        raw_df = pd.read_csv(csv_path, skiprows=marker_idx + 1, nrows=nrows, dtype=str)
        if {"1", "2", "3"}.issubset(raw_df.columns):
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
            out["timestamp"] = pd.Timestamp("2026-01-04T00:00:00Z")
            print("WARNING: Timestamp fallback active (2026-01-04T00:00:00Z).", flush=True)

        for col in REQUIRED_ROLES:
            out.loc[out[col] <= MISSING_SENTINEL + 1, col] = np.nan

        median_t = out["temp"].median(skipna=True)
        out["temp_c"] = out["temp"] - 273.15 if pd.notna(median_t) and median_t > 150.0 else out["temp"]

        out = out.loc[
            out["lat"].between(-90.0, 90.0) & out["lon"].between(-180.0, 180.0) & out["wind_speed"].ge(0.0)
        ].dropna(subset=[*REQUIRED_ROLES, "temp_c", "timestamp"]).copy()

        out["alt_clamped"] = np.clip(out["alt"], 0.0, self.max_flight_alt_m)
        out["pressure_hpa"] = out["alt_clamped"].apply(
            lambda a: select_pressure_level(float(a), self.max_flight_alt_m)
        )
        rad = np.deg2rad(out["wind_dir"])
        out["u_wind"] = -out["wind_speed"] * np.sin(rad)
        out["v_wind"] = -out["wind_speed"] * np.cos(rad)
        return out.reset_index(drop=True)