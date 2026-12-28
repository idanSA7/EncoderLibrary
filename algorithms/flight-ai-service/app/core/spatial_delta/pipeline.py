from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any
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


class SpatialDeltaPipeline:
    """חיבור Mean Shift, סימון חריגים, אימון Ordinary Kriging והכנת פלט ל-CatBoost."""

    FEATURE_COLS = [
        "lat", "lon", "alt_clamped",
        "temp_c", "u_wind", "v_wind",
        "delta_temp_c", "delta_u_wind", "delta_v_wind",
    ]

    # מאתחל את כל רכיבי הפייפליין (קאש, לקוח API, טוען AMDAR, מחשב דלתא וקלאסטרינג)
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cache_store = UpperWeatherCacheStore(config.cache_path)
        self.client = OpenMeteoUpperClient(self.cache_store)
        self.loader = AmdarCsvLoader(max_flight_alt_m=config.max_flight_alt_m)
        self.delta_calc = DeltaCalculator(self.client)
        self.clusterer = FlightMeanShiftClusterer()

    # מסמן חריגים קיצוניים, מסנן אשכולות קטנים ומחשב מרכזי עוגנים וקואורדינטות ל-Kriging
    def _clean_anchors(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        clean_mask = (
            df["delta_temp_c"].abs().le(self.config.max_abs_delta_temp_c)
            & df["delta_u_wind"].abs().le(self.config.max_abs_delta_wind_ms)
            & df["delta_v_wind"].abs().le(self.config.max_abs_delta_wind_ms)
        )
        df["is_outlier"] = ~clean_mask
        # fallback לנתונים המלאים אם סינון החריגים השאיר פחות מ-2 שורות
        df_clean = df.loc[clean_mask] if clean_mask.sum() >= 2 else df

        counts = df_clean["cluster"].value_counts()
        valid = counts[counts >= self.config.min_cluster_size_for_anchors].index
        src = df_clean[df_clean["cluster"].isin(valid)] if len(valid) >= 2 else df_clean

        centers = src.groupby("cluster", as_index=False)[self.FEATURE_COLS].mean()
        coords = centers[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)
        return src, centers, coords

    # מחשב שונות ייחוס חציונית מתוך העוגנים כדי לנרמל אחוז אי-ודאות בצורה עקבית
    @staticmethod
    def _estimate_ref_variances(models: dict[str, OrdinaryKriging], coords: np.ndarray) -> UncertaintyConfig:
        """מחשב שונות ייחוס מתוך העוגנים כדי לנרמל אחוז אי-ודאות בצורה עקבית."""
        vars_by_key: dict[str, list[float]] = {"temp": [], "u": [], "v": []}
        for pt in coords:
            for key in ("temp", "u", "v"):
                _, var = models[key].predict(pt)
                if np.isfinite(var) and var >= 0.0:
                    vars_by_key[key].append(float(var))

        def _med(vals: list[float]) -> float:
            if not vals:
                return 1.0
            m = float(np.median(vals))
            return m if m > 1e-9 else 1.0

        return UncertaintyConfig(
            ref_var_temp=_med(vars_by_key["temp"]),
            ref_var_u=_med(vars_by_key["u"]),
            ref_var_v=_med(vars_by_key["v"]),
        )

    # שומר את ה-CSV המעובד ואת ה-bundle של המודלים והקונפיגורציה לדיסק
    def _save(
        self,
        df: pd.DataFrame,
        centers: pd.DataFrame,
        coords: np.ndarray,
        models: dict[str, OrdinaryKriging],
        uncertainty_cfg: UncertaintyConfig,
    ) -> None:
        self.config.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.config.models_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.config.out_csv, index=False)

        bundle: dict[str, Any] = {
            "feature_cols": self.FEATURE_COLS,
            "anchor_coords": coords,
            "cluster_centers": centers,
            **{f"kriging_{k}": v for k, v in models.items()},
            "uncertainty_config": uncertainty_cfg.to_dict(),
            "config": self.config,
        }
        with open(self.config.models_path, "wb") as f:
            pickle.dump(bundle, f)

    # בונה DataFrame של פיצ'רי Kriging ואי-ודאות עבור נקודות יעד לשימוש ב-CatBoost
    @staticmethod
    def build_catboost_features(
        bundle: dict[str, Any],
        coords: np.ndarray,
    ) -> pd.DataFrame:
        """מייצר DataFrame של פיצ'רים ל-CatBoost: דלתאות חזויות + שונויות + אחוז אי-ודאות."""
        pts = np.asarray(coords, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)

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

        rows: list[dict[str, float]] = []
        m_temp: OrdinaryKriging = bundle["kriging_temp"]
        m_u: OrdinaryKriging = bundle["kriging_u"]
        m_v: OrdinaryKriging = bundle["kriging_v"]

        for pt in pts:
            p_t, v_t = m_temp.predict(pt)
            p_u, v_u = m_u.predict(pt)
            p_v, v_v = m_v.predict(pt)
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

    # מריץ מקצה לקצה את הטעינה, הדלתא, Mean Shift, אימון Kriging, השמירה ובדיקת סניטי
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
        # מאמן מודל Kriging נפרד לכל יעד דלתא (טמפרטורה, u, v)
        for key, col in targets:
            m = OrdinaryKriging()
            m.fit(coords, centers[col].to_numpy(dtype=float))
            models[key] = m

        uncertainty_cfg = self._estimate_ref_variances(models, coords)
        self._save(df_delta, centers, coords, models, uncertainty_cfg)
        print(f"Valid rows: {len(df_delta)} | Clean: {len(src)} | Anchors: {len(coords)}", flush=True)

        # בדיקת סניטי: משווים נקודת עוגן לנקודה מוסטית במרחב ובגובה
        shifted = coords[0] + np.array([0.2, 0.2, 100.0])
        sample_df = self.build_catboost_features(
            {
                "kriging_temp": models["temp"],
                "kriging_u": models["u"],
                "kriging_v": models["v"],
                "uncertainty_config": uncertainty_cfg.to_dict(),
            },
            np.vstack([coords[0], shifted]),
        )
        for col in targets:
            key, delta_col = col
            pred, var = models[key].predict(shifted)
            print(f"  {delta_col} -> pred={pred:.4f}, var={var:.6f}", flush=True)
        print(f"  uncertainty_pct (anchor vs shifted): {sample_df['uncertainty_pct'].round(2).tolist()}", flush=True)