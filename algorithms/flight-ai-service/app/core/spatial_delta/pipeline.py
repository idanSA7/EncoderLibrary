from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.spatial_delta.amdar_loader import AmdarCsvLoader
from app.core.spatial_delta.delta_calculator import DeltaCalculator
from app.core.spatial_delta.open_meteo_client import (
    MAX_FLIGHT_ALT_M,
    OpenMeteoUpperClient,
    UpperWeatherCacheStore,
)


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


class SpatialDeltaPipeline:
    """חיבור Mean Shift, סימון חריגים ואימון Ordinary Kriging על עוגנים נקיים."""

    FEATURE_COLS = [
        "lat", "lon", "alt_clamped",
        "temp_c", "u_wind", "v_wind",
        "delta_temp_c", "delta_u_wind", "delta_v_wind",
    ]

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cache_store = UpperWeatherCacheStore(config.cache_path)
        self.client = OpenMeteoUpperClient(self.cache_store)
        self.loader = AmdarCsvLoader(max_flight_alt_m=config.max_flight_alt_m)
        self.delta_calc = DeltaCalculator(self.client)
        self.clusterer = FlightMeanShiftClusterer()

    def _clean_anchors(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        clean_mask = (
            df["delta_temp_c"].abs().le(self.config.max_abs_delta_temp_c)
            & df["delta_u_wind"].abs().le(self.config.max_abs_delta_wind_ms)
            & df["delta_v_wind"].abs().le(self.config.max_abs_delta_wind_ms)
        )
        df["is_outlier"] = ~clean_mask
        df_clean = df.loc[clean_mask] if clean_mask.sum() >= 2 else df

        counts = df_clean["cluster"].value_counts()
        valid = counts[counts >= self.config.min_cluster_size_for_anchors].index
        src = df_clean[df_clean["cluster"].isin(valid)] if len(valid) >= 2 else df_clean

        centers = src.groupby("cluster", as_index=False)[self.FEATURE_COLS].mean()
        coords = centers[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)
        return src, centers, coords

    def _save(self, df: pd.DataFrame, centers: pd.DataFrame, coords: np.ndarray, models: dict) -> None:
        self.config.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.config.models_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.config.out_csv, index=False)

        bundle = {
            "feature_cols": self.FEATURE_COLS,
            "anchor_coords": coords,
            "cluster_centers": centers,
            **{f"kriging_{k}": v for k, v in models.items()},
            "config": self.config,
        }
        with open(self.config.models_path, "wb") as f:
            pickle.dump(bundle, f)

    def run(self) -> None:
        self.cache_store.load()
        df_raw = self.loader.load(self.config.amdar_csv, nrows=self.config.nrows)
        df_delta = self.delta_calc.attach_deltas(df_raw)
        self.cache_store.save()

        if len(df_delta) < 2:
            raise RuntimeError("Not enough valid rows with API delta to run Mean Shift and Kriging.")

        df_delta["cluster"] = self.clusterer.fit_predict(df_delta[self.FEATURE_COLS].to_numpy(dtype=float))
        src, centers, coords = self._clean_anchors(df_delta)

        targets = [("temp", "delta_temp_c"), ("u", "delta_u_wind"), ("v", "delta_v_wind")]
        models: dict[str, OrdinaryKriging] = {}
        for key, col in targets:
            m = OrdinaryKriging()
            m.fit(coords, centers[col].to_numpy(dtype=float))
            models[key] = m

        self._save(df_delta, centers, coords, models)
        print(f"Valid rows: {len(df_delta)} | Clean: {len(src)} | Anchors: {len(coords)}", flush=True)

        shifted = coords[0] + np.array([0.2, 0.2, 100.0])
        for key, col in targets:
            pred, var = models[key].predict(shifted)
            print(f"  {col} -> pred={pred:.4f}, var={var:.6f}", flush=True)