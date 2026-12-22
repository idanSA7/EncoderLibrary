from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import re
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.spatial_delta.open_meteo_client import (
    MAX_FLIGHT_ALT_M,
    OpenMeteoUpperClient,
    UpperWeatherCacheStore,
    select_pressure_level,
)

MISSING_SENTINEL = -9999999.0


@dataclass(frozen=True)
class PipelineConfig:
    amdar_csv: Path
    cache_path: Path
    out_csv: Path
    models_path: Path
    nrows: int = 2000
    max_flight_alt_m: float = MAX_FLIGHT_ALT_M
    max_abs_delta_temp_c: float = 30.0
    max_abs_delta_wind_ms: float = 25.0
    min_cluster_size_for_anchors: int = 2


class AmdarCsvLoader:
    """אחראי על קריאת קובץ AMDAR, מיפוי עמודות, ניקוי יחידות ומיפוי לחץ."""

    def __init__(self, max_flight_alt_m: float = MAX_FLIGHT_ALT_M) -> None:
        self.max_flight_alt_m = max_flight_alt_m

    @staticmethod
    def _scan_header(csv_path: Path) -> tuple[int, dict[str, str]]:
        data_marker_idx = None
        col_names: dict[str, str] = {}

        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            for idx, raw_line in enumerate(f):
                line = raw_line.strip()
                low = line.lower()
                if low == "data" or low.startswith("data,"):
                    data_marker_idx = idx
                    break
                m = re.match(r"^long_name,(\d+),([^,]+)", line)
                if m:
                    col_names[m.group(1)] = m.group(2).strip().lower()

        if data_marker_idx is None:
            raise ValueError("Could not find 'data' marker line in AMDAR CSV.")
        return data_marker_idx, col_names

    @staticmethod
    def _drop_index_headers(raw_df: pd.DataFrame) -> pd.DataFrame:
        if not {"1", "2", "3"}.issubset(raw_df.columns):
            return raw_df
        mask = (
            raw_df["1"].astype(str).str.strip().eq("1")
            & raw_df["2"].astype(str).str.strip().eq("2")
            & raw_df["3"].astype(str).str.strip().eq("3")
        )
        return raw_df.loc[~mask].copy()

    @staticmethod
    def _map_roles(
        raw_df: pd.DataFrame, col_names: dict[str, str]
    ) -> dict[str, str]:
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
            elif "air_temperature" in long_name and "precision" not in long_name:
                role_to_col["temp"] = col_id
            elif "temp" in long_name and "precision" not in long_name:
                role_to_col.setdefault("temp", col_id)
            elif "wind_speed" in long_name or "wind speed" in long_name:
                role_to_col.setdefault("wind_speed", col_id)
            elif "wind_dir" in long_name or "wind direction" in long_name:
                role_to_col.setdefault("wind_dir", col_id)

        required = ["lat", "lon", "alt", "temp", "wind_speed", "wind_dir"]
        missing = [r for r in required if r not in role_to_col]
        if missing:
            raise ValueError(
                f"Missing mapped columns {missing}. Detected long_names: {col_names}"
            )
        return role_to_col

    @staticmethod
    def _build_timestamp(raw_df: pd.DataFrame) -> pd.Series | None:
        time_cols = ["1", "2", "3", "4", "5", "6"]
        if not all(c in raw_df.columns for c in time_cols):
            return None

        t_df = raw_df[time_cols].apply(pd.to_numeric, errors="coerce").rename(
            columns={
                "1": "year",
                "2": "month",
                "3": "day",
                "4": "hour",
                "5": "minute",
                "6": "second",
            }
        )
        t_df["second"] = t_df["second"].where(t_df["second"] >= 0, 0)
        parsed = pd.to_datetime(t_df, utc=True, errors="coerce")
        return parsed if parsed.notna().any() else None

    def load(self, csv_path: Path, nrows: int = 2000) -> pd.DataFrame:
        marker_idx, col_names = self._scan_header(csv_path)
        raw_df = pd.read_csv(
            csv_path, skiprows=marker_idx + 1, nrows=nrows, dtype=str
        )
        raw_df = self._drop_index_headers(raw_df)
        role_to_col = self._map_roles(raw_df, col_names)

        out = pd.DataFrame({
            role: pd.to_numeric(raw_df[col_id], errors="coerce")
            for role, col_id in role_to_col.items()
        })

        ts_series = self._build_timestamp(raw_df)
        if ts_series is not None:
            out["timestamp"] = ts_series
            role_to_col["timestamp"] = "1..6(Y-M-D H:M:S)"
        else:
            out["timestamp"] = pd.Timestamp("2026-01-04T00:00:00Z")
            print(
                "WARNING: Timestamp fallback active (2026-01-04T00:00:00Z).",
                flush=True,
            )

        print(f"Mapped AMDAR columns: {role_to_col}", flush=True)

        for col in ["lat", "lon", "alt", "temp", "wind_speed", "wind_dir"]:
            out.loc[out[col] <= MISSING_SENTINEL + 1, col] = np.nan

        temp_median = out["temp"].median(skipna=True)
        out["temp_c"] = (
            out["temp"] - 273.15
            if pd.notna(temp_median) and temp_median > 150.0
            else out["temp"]
        )

        out = out.loc[
            out["lat"].between(-90.0, 90.0)
            & out["lon"].between(-180.0, 180.0)
            & out["wind_speed"].ge(0.0)
        ].dropna(
            subset=[
                "lat",
                "lon",
                "alt",
                "temp_c",
                "wind_speed",
                "wind_dir",
                "timestamp",
            ]
        )

        out["alt_clamped"] = np.clip(out["alt"], 0.0, self.max_flight_alt_m)
        out["pressure_hpa"] = out["alt_clamped"].apply(
            lambda a: select_pressure_level(float(a), self.max_flight_alt_m)
        )

        u, v = DeltaCalculator.wind_to_uv(out["wind_speed"], out["wind_dir"])
        out["u_wind"] = u
        out["v_wind"] = v
        return out.reset_index(drop=True)


class DeltaCalculator:
    """אחראי על המרות וקטורי רוח וחישוב דלתא מול Open-Meteo."""

    def __init__(self, client: OpenMeteoUpperClient) -> None:
        self.client = client

    @staticmethod
    def wind_to_uv(
        speed: pd.Series, direction_deg: pd.Series
    ) -> tuple[pd.Series, pd.Series]:
        rad = np.deg2rad(direction_deg)
        return -speed * np.sin(rad), -speed * np.cos(rad)

    def attach_deltas(self, df: pd.DataFrame) -> pd.DataFrame:
        api_temp, api_spd, api_dir = [], [], []
        total = len(df)

        for idx, row in enumerate(df.itertuples(index=False), start=1):
            ts = pd.Timestamp(row.timestamp).tz_convert("UTC")
            hourly_map = self.client.fetch_hourly(
                float(row.lat), float(row.lon), ts.strftime("%Y-%m-%d")
            )
            pt = hourly_map.get(ts.strftime("%Y-%m-%dT%H"), {}).get(
                str(int(row.pressure_hpa)), {}
            )
            api_temp.append(pt.get("temp_c", np.nan))
            api_spd.append(pt.get("wind_speed", np.nan))
            api_dir.append(pt.get("wind_dir", np.nan))

            if idx % 25 == 0 or idx == total:
                print(
                    f"Progress: {idx}/{total} | cache size: {len(self.client.cache_store)}",
                    flush=True,
                )

        out = df.copy()
        out["api_temp_c"] = pd.to_numeric(api_temp, errors="coerce")
        out["api_wind_speed"] = pd.to_numeric(api_spd, errors="coerce")
        out["api_wind_dir"] = pd.to_numeric(api_dir, errors="coerce")

        api_u, api_v = self.wind_to_uv(
            out["api_wind_speed"], out["api_wind_dir"]
        )
        out["api_u_wind"] = api_u
        out["api_v_wind"] = api_v

        out["delta_temp_c"] = out["temp_c"] - out["api_temp_c"]
        out["delta_u_wind"] = out["u_wind"] - out["api_u_wind"]
        out["delta_v_wind"] = out["v_wind"] - out["api_v_wind"]

        return out.dropna(
            subset=["delta_temp_c", "delta_u_wind", "delta_v_wind"]
        ).reset_index(drop=True)


class SpatialDeltaPipeline:
    """מריץ קלאסטרינג Mean Shift, סימון חריגים ואימון Ordinary Kriging."""

    FEATURE_COLS = [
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

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cache_store = UpperWeatherCacheStore(config.cache_path)
        self.client = OpenMeteoUpperClient(self.cache_store)
        self.loader = AmdarCsvLoader(max_flight_alt_m=config.max_flight_alt_m)
        self.delta_calc = DeltaCalculator(self.client)
        self.clusterer = FlightMeanShiftClusterer()

    def _flag_outliers(self, df_delta: pd.DataFrame) -> pd.DataFrame:
        clean_mask = (
            df_delta["delta_temp_c"].abs().le(self.config.max_abs_delta_temp_c)
            & df_delta["delta_u_wind"]
            .abs()
            .le(self.config.max_abs_delta_wind_ms)
            & df_delta["delta_v_wind"]
            .abs()
            .le(self.config.max_abs_delta_wind_ms)
        )
        out = df_delta.copy()
        out["is_outlier"] = ~clean_mask
        return out

    def _build_clean_anchors(
        self, df_delta: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        df_clean = df_delta.loc[~df_delta["is_outlier"]].copy()
        if len(df_clean) < 2:
            df_clean = df_delta.copy()

        counts = df_clean["cluster"].value_counts()
        valid_clusters = counts[
            counts >= self.config.min_cluster_size_for_anchors
        ].index
        anchors_src = (
            df_clean[df_clean["cluster"].isin(valid_clusters)]
            if len(valid_clusters) >= 2
            else df_clean
        )

        centers_df = anchors_src.groupby("cluster", as_index=False)[
            self.FEATURE_COLS
        ].mean()
        anchor_coords = centers_df[["lat", "lon", "alt_clamped"]].to_numpy(
            dtype=float
        )
        return anchors_src, centers_df, anchor_coords

    @staticmethod
    def _fit_kriging_models(
        anchor_coords: np.ndarray, centers_df: pd.DataFrame
    ) -> dict[str, OrdinaryKriging]:
        models: dict[str, OrdinaryKriging] = {}
        for key, col in [
            ("temp", "delta_temp_c"),
            ("u", "delta_u_wind"),
            ("v", "delta_v_wind"),
        ]:
            model = OrdinaryKriging()
            model.fit(anchor_coords, centers_df[col].to_numpy(dtype=float))
            models[key] = model
        return models

    def _save_artifacts(
        self,
        df_delta: pd.DataFrame,
        centers_df: pd.DataFrame,
        anchor_coords: np.ndarray,
        models: dict[str, OrdinaryKriging],
    ) -> None:
        self.config.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.config.models_path.parent.mkdir(parents=True, exist_ok=True)
        df_delta.to_csv(self.config.out_csv, index=False)

        bundle = {
            "feature_cols": self.FEATURE_COLS,
            "anchor_coords": anchor_coords,
            "cluster_centers": centers_df,
            "kriging_temp": models["temp"],
            "kriging_u": models["u"],
            "kriging_v": models["v"],
            "max_flight_alt_m": self.config.max_flight_alt_m,
            "max_abs_delta_temp_c": self.config.max_abs_delta_temp_c,
            "max_abs_delta_wind_ms": self.config.max_abs_delta_wind_ms,
            "min_cluster_size_for_anchors": self.config.min_cluster_size_for_anchors,
        }
        with open(self.config.models_path, "wb") as f:
            pickle.dump(bundle, f)

    def run(self) -> None:
        df_raw = self.loader.load(
            self.config.amdar_csv, nrows=self.config.nrows
        )
        self.cache_store.load()
        df_delta = self.delta_calc.attach_deltas(df_raw)
        self.cache_store.save()

        if len(df_delta) < 2:
            raise RuntimeError(
                "Not enough valid rows with API delta to run Mean Shift and Kriging."
            )

        X = df_delta[self.FEATURE_COLS].to_numpy(dtype=float)
        df_delta["cluster"] = self.clusterer.fit_predict(X)
        df_delta = self._flag_outliers(df_delta)

        anchors_src, centers_df, anchor_coords = self._build_clean_anchors(
            df_delta
        )
        models = self._fit_kriging_models(anchor_coords, centers_df)
        self._save_artifacts(df_delta, centers_df, anchor_coords, models)

        print(
            f"Valid rows with delta: {len(df_delta)} | Clean for anchors: {len(anchors_src)} | Anchors: {len(anchor_coords)}",
            flush=True,
        )
        print(f"Saved dataset to: {self.config.out_csv}", flush=True)
        print(
            f"Saved fitted Kriging models to: {self.config.models_path}",
            flush=True,
        )

        shifted = anchor_coords[0] + np.array([0.2, 0.2, 100.0])
        print(f"Shifted Kriging @ {shifted.tolist()}:", flush=True)
        for label, key in [
            ("delta_temp_c", "temp"),
            ("delta_u_wind", "u"),
            ("delta_v_wind", "v"),
        ]:
            pred, var = models[key].predict(shifted)
            print(f"  {label} -> pred={pred:.4f}, var={var:.6f}", flush=True)