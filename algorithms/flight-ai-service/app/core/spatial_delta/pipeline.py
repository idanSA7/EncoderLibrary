from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.mean_shift.config import DEFAULT_MEAN_SHIFT_CONFIG, MeanShiftConfig
from app.core.spatial_delta.amdar_loader import AmdarCsvLoader
from app.core.spatial_delta.delta_calculator import DeltaCalculator
from app.core.spatial_delta.open_meteo_client import (
    MAX_FLIGHT_ALT_M,
    OpenMeteoUpperClient,
    UpperWeatherCacheStore,
)
from app.core.spatial_delta.uncertainty_estimator import (
    UncertaintyConfig,
    variance_to_uncertainty_pct,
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
    region_filter: str | None = None
    cluster_weights: tuple[float, ...] = DEFAULT_MEAN_SHIFT_CONFIG.feature_weights


class SpatialDeltaPipeline:
    """חיבור Mean Shift (מיקום + מזג אוויר), סימון חריגים, אימון Ordinary Kriging והכנת פלט ל-CatBoost."""

    CLUSTER_COLS = [
        "lat", "lon", "alt_clamped",
        "temp_c", "u_wind", "v_wind",
    ]

    SUMMARY_COLS = [
        "lat", "lon", "alt_clamped",
        "temp_c", "u_wind", "v_wind",
        "delta_temp_c", "delta_u_wind", "delta_v_wind",
    ]

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cache_store = UpperWeatherCacheStore(config.cache_path)
        self.client = OpenMeteoUpperClient(self.cache_store)
        self.loader = AmdarCsvLoader(
            max_flight_alt_m=config.max_flight_alt_m,
            region_filter=config.region_filter,
        )
        self.delta_calc = DeltaCalculator(self.client)
        ms_cfg = MeanShiftConfig(feature_weights=config.cluster_weights)
        self.clusterer = FlightMeanShiftClusterer(ms_cfg)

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

        centers = src.groupby("cluster", as_index=False)[self.SUMMARY_COLS].mean()
        coords = centers[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)
        return src, centers, coords

    @staticmethod
    def _fit_kriging_for_points(coords: np.ndarray, deltas: np.ndarray) -> OrdinaryKriging:
        model = OrdinaryKriging()
        if len(coords) >= 2:
            model.fit(coords, deltas)
        elif len(coords) == 1:
            dup_coords = np.vstack([coords, coords + np.array([1e-4, 1e-4, 1.0])])
            dup_deltas = np.array([deltas[0], deltas[0]], dtype=float)
            model.fit(dup_coords, dup_deltas)
        return model

    @staticmethod
    def _estimate_ref_variances(
        global_models: dict[str, OrdinaryKriging],
        coords: np.ndarray,
        sample_coords: np.ndarray | None = None,
    ) -> UncertaintyConfig:
        """מחשב שונות ייחוס מבוססת-סביבה (ולא רק נקודות עוגן) כדי למנוע רוויה קבועה ב-100%."""
        eval_pts = coords
        if sample_coords is not None and len(sample_coords) > 0:
            step = max(1, len(sample_coords) // 256)
            sampled = np.asarray(sample_coords[::step], dtype=float)[:256]
            eval_pts = np.vstack([coords, sampled]) if len(coords) > 0 else sampled

        vars_by_key: dict[str, list[float]] = {"temp": [], "u": [], "v": []}
        for pt in eval_pts:
            for key in ("temp", "u", "v"):
                _, var = global_models[key].predict(pt)
                if np.isfinite(var) and var > 0.0:
                    vars_by_key[key].append(float(var))

        def _ref(key: str) -> float:
            vals = vars_by_key[key]
            sill = float(getattr(global_models[key], "_sill", 1.0) or 1.0)
            if not vals:
                return max(sill, 1e-3)
            med = float(np.median(vals))
            ref = max(med, 0.5 * sill)
            return ref if np.isfinite(ref) and ref > 1e-9 else 1.0

        return UncertaintyConfig(
            ref_var_temp=_ref("temp"),
            ref_var_u=_ref("u"),
            ref_var_v=_ref("v"),
        )

    def _save(
        self,
        df: pd.DataFrame,
        centers: pd.DataFrame,
        coords: np.ndarray,
        global_models: dict[str, OrdinaryKriging],
        cluster_models: dict[int, dict[str, OrdinaryKriging]],
        uncertainty_cfg: UncertaintyConfig,
    ) -> None:
        self.config.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.config.models_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.config.out_csv, index=False)

        bundle: dict[str, Any] = {
            "feature_cols": self.CLUSTER_COLS,
            "summary_cols": self.SUMMARY_COLS,
            "anchor_coords": coords,
            "cluster_centers": centers,
            "cluster_scaler": self.clusterer.scaler,
            "cluster_weights": np.asarray(self.config.cluster_weights, dtype=float),
            "cluster_models": cluster_models,
            **{f"kriging_{k}": v for k, v in global_models.items()},
            "uncertainty_config": uncertainty_cfg.to_dict(),
            "config": self.config,
        }
        with open(self.config.models_path, "wb") as f:
            pickle.dump(bundle, f)

    @staticmethod
    def _match_cluster_id(
        bundle: dict[str, Any],
        query_vec: np.ndarray,
    ) -> int | None:
        centers: pd.DataFrame | None = bundle.get("cluster_centers")
        scaler = bundle.get("cluster_scaler")
        weights = bundle.get("cluster_weights")
        cluster_models: dict[int, dict[str, OrdinaryKriging]] = bundle.get("cluster_models", {})

        if centers is None or scaler is None or not cluster_models:
            return None

        cols = [c for c in SpatialDeltaPipeline.CLUSTER_COLS if c in centers.columns]
        if len(cols) != len(SpatialDeltaPipeline.CLUSTER_COLS) or "cluster" not in centers.columns:
            return None

        center_mat = centers[cols].to_numpy(dtype=float)
        scaled_centers = scaler.transform(center_mat)
        scaled_query = scaler.transform(query_vec.reshape(1, -1))

        if weights is not None and len(weights) == len(cols):
            w = np.asarray(weights, dtype=float)
            scaled_centers = scaled_centers * w
            scaled_query = scaled_query * w

        dists = np.linalg.norm(scaled_centers - scaled_query, axis=1)
        order = np.argsort(dists)
        for idx in order:
            cid = int(centers.iloc[int(idx)]["cluster"])
            if cid in cluster_models:
                return cid
        return None

    @staticmethod
    def build_catboost_features(
        bundle: dict[str, Any],
        coords: np.ndarray,
        weather_forecast: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """מייצר DataFrame של פיצ'רים ל-CatBoost: שיוך לאשכול (מיקום+מזג אוויר) + קריגינג."""
        pts = np.asarray(coords, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)

        if weather_forecast is not None:
            wx = np.asarray(weather_forecast, dtype=float)
            if wx.ndim == 1:
                wx = wx.reshape(1, -1)
            if len(wx) != len(pts):
                raise ValueError("weather_forecast length must match coords length.")
        else:
            wx = None

        cfg_dict = bundle.get("uncertainty_config", {})
        unc_cfg = UncertaintyConfig(
            ref_var_temp=float(cfg_dict.get("ref_var_temp", 1.0)),
            ref_var_u=float(cfg_dict.get("ref_var_u", 1.0)),
            ref_var_v=float(cfg_dict.get("ref_var_v", 1.0)),
            weight_temp=float(cfg_dict.get("weight_temp", 1.0 / 3.0)),
            weight_u=float(cfg_dict.get("weight_u", 1.0 / 3.0)),
            weight_v=float(cfg_dict.get("weight_v", 1.0 / 3.0)),
            cap_pct=float(cfg_dict.get("cap_pct", 100.0)),
        )

        global_models = {
            "temp": bundle["kriging_temp"],
            "u": bundle["kriging_u"],
            "v": bundle["kriging_v"],
        }
        cluster_models: dict[int, dict[str, OrdinaryKriging]] = bundle.get("cluster_models", {})

        rows: list[dict[str, float]] = []
        for i, pt in enumerate(pts):
            chosen_models = global_models
            if wx is not None:
                query_vec = np.concatenate([pt[:3], wx[i, :3]])
                cid = SpatialDeltaPipeline._match_cluster_id(bundle, query_vec)
                if cid is not None and cid in cluster_models:
                    chosen_models = cluster_models[cid]

            p_t, v_t = chosen_models["temp"].predict(pt)
            p_u, v_u = chosen_models["u"].predict(pt)
            p_v, v_v = chosen_models["v"].predict(pt)
            u_pct = float(variance_to_uncertainty_pct(v_t, v_u, v_v, unc_cfg))
            rows.append({
                "kriging_delta_temp_c": float(p_t),
                "kriging_delta_u_wind": float(p_u),
                "kriging_delta_v_wind": float(p_v),
                "kriging_var_temp_c": float(v_t),
                "kriging_var_u_wind": float(v_u),
                "kriging_var_v_wind": float(v_v),
                "uncertainty_pct": u_pct,
            })

        return pd.DataFrame(rows)

    def run(self) -> None:
        self.cache_store.load()
        df_raw = self.loader.load(self.config.amdar_csv, nrows=self.config.nrows)
        df_delta = self.delta_calc.attach_deltas(df_raw)
        self.cache_store.save()

        if len(df_delta) < 2:
            raise RuntimeError("Not enough valid rows with API delta to run Mean Shift and Kriging.")

        df_delta["cluster"] = self.clusterer.fit_predict(
            df_delta[self.CLUSTER_COLS].to_numpy(dtype=float)
        )
        src, centers, coords = self._clean_anchors(df_delta)

        targets = [("temp", "delta_temp_c"), ("u", "delta_u_wind"), ("v", "delta_v_wind")]
        global_models: dict[str, OrdinaryKriging] = {}
        for key, col in targets:
            global_models[key] = self._fit_kriging_for_points(
                coords,
                centers[col].to_numpy(dtype=float),
            )

        cluster_models: dict[int, dict[str, OrdinaryKriging]] = {}
        for cid, grp in src.groupby("cluster"):
            c_coords = grp[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)
            c_models: dict[str, OrdinaryKriging] = {}
            for key, col in targets:
                c_models[key] = self._fit_kriging_for_points(
                    c_coords,
                    grp[col].to_numpy(dtype=float),
                )
            cluster_models[int(cid)] = c_models

        sample_coords = df_delta[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)
        uncertainty_cfg = self._estimate_ref_variances(global_models, coords, sample_coords=sample_coords)
        self._save(df_delta, centers, coords, global_models, cluster_models, uncertainty_cfg)