from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

# הוספת תיקיית השורש של השירות ל-sys.path כדי שהייבוא של app יעבוד מכל מקום
SERVICE_ROOT = Path(__file__).resolve().parents[2]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

import matplotlib

matplotlib.use("Qt5Agg")

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.kriging.config import KrigingConfig
from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.mean_shift.config import MeanShiftConfig

ARTIFACTS_DIR = SERVICE_ROOT / "data" / "artifacts"
CACHE_DIR = SERVICE_ROOT / "data" / "cache"

CSV_CANDIDATES = [
    ARTIFACTS_DIR / "amdar_delta_clustered.csv",
    Path(__file__).resolve().parent / "amdar_delta_clustered.csv",
]
MODELS_PATH = ARTIFACTS_DIR / "kriging_models.pkl"
CACHE_CANDIDATES = [
    CACHE_DIR / "weather_api_upper_cache.json",
    ARTIFACTS_DIR / "weather_api_upper_cache.json",
    Path(__file__).resolve().parent / "weather_api_upper_cache.json",
]

TARGET_COLS = ["delta_temp_c", "delta_u_wind", "delta_v_wind"]
MIN_CLUSTER_SIZE = 2
HIGH_ALT_TEMP_THRESHOLD_M = 8000.0
HIGH_ALT_MAX_TEMP_C = -15.0


def _resolve_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def _idw_surface(
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    src_vals: np.ndarray,
    grid_lon: np.ndarray,
    grid_lat: np.ndarray,
    power: float = 2.0,
    smoothing: float = 1.5,
) -> np.ndarray:
    # אינטרפולציית IDW מוחלקת למניעת חצאי מפה ריקים כשיש מעט עוגנים גלובליים
    dx = grid_lon[..., None] - src_lon[None, None, :]
    dy = grid_lat[..., None] - src_lat[None, None, :]
    dist_sq = dx * dx + dy * dy + smoothing
    weights = 1.0 / (dist_sq ** (power / 2.0))
    w_sum = np.sum(weights, axis=2)
    num = np.sum(weights * src_vals[None, None, :], axis=2)
    return np.where(w_sum > 0.0, num / np.maximum(w_sum, 1e-12), 0.0)


class VortexDeltaPipelineGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VORTEX - Delta, Mean Shift & Kriging Verification GUI")
        self.setGeometry(80, 80, 1360, 860)

        self.kriging_config = KrigingConfig(
            default_range_a=40.0,
            default_sill_c=0.5,
            min_variance_floor=1e-4,
        )
        self.saved_models_bundle: dict | None = self._load_saved_models()

        bandwidth = 0.85
        if isinstance(self.saved_models_bundle, dict):
            bandwidth = float(self.saved_models_bundle.get("bandwidth", bandwidth))

        self.clusterer = FlightMeanShiftClusterer(
            config=MeanShiftConfig(bandwidth=bandwidth)
        )
        self.kriging = OrdinaryKriging(config=self.kriging_config)

        self.current_step = 0
        self.anim_frame = 0
        self.max_anim_frames = 12
        self.show_variance_map = False

        self.df: pd.DataFrame | None = None
        self.df_clean: pd.DataFrame | None = None
        self.anchors_df: pd.DataFrame | None = None
        self.anchor_coords: np.ndarray | None = None
        self.scaled_data: np.ndarray | None = None
        self.shift_trajectories: list[np.ndarray] = []
        self.cbar = None
        self.cax = None
        self._anim_lines = []
        self._anim_scatter = None
        self.used_synthetic = False
        self.csv_source_name = "None"
        self.ms_label_counts_txt = ""

        self.cache_count = self._load_cache_count()
        self._load_dataset()
        self._init_ui()

    def _load_saved_models(self) -> dict | None:
        if not MODELS_PATH.exists():
            return None
        try:
            with MODELS_PATH.open("rb") as fh:
                data = pickle.load(fh)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _load_cache_count(self) -> int:
        cache_path = _resolve_existing(CACHE_CANDIDATES)
        if cache_path is None:
            return 0
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return len(data) if isinstance(data, dict) else 0
        except Exception:
            return 0

    def _load_dataset(self) -> None:
        csv_path = _resolve_existing(CSV_CANDIDATES)
        if csv_path is not None:
            df = pd.read_csv(csv_path)
            required = {"lat", "lon", "alt_clamped", "cluster", *TARGET_COLS}
            if required.issubset(df.columns):
                self.df = df.copy()
                phys_invalid = pd.Series(False, index=self.df.index)
                if "alt" in self.df.columns and "temp_c" in self.df.columns:
                    phys_invalid = (
                        self.df["alt"].gt(HIGH_ALT_TEMP_THRESHOLD_M)
                        & self.df["temp_c"].gt(HIGH_ALT_MAX_TEMP_C)
                    )

                delta_invalid = (
                    self.df["delta_temp_c"].abs().gt(30.0)
                    | self.df["delta_u_wind"].abs().gt(25.0)
                    | self.df["delta_v_wind"].abs().gt(25.0)
                )
                if "is_outlier" in self.df.columns:
                    self.df["is_outlier"] = (
                        self.df["is_outlier"].astype(bool) | phys_invalid | delta_invalid
                    )
                else:
                    self.df["is_outlier"] = (phys_invalid | delta_invalid).astype(bool)

                self.used_synthetic = False
                self.csv_source_name = str(csv_path.relative_to(SERVICE_ROOT))
                self._rebuild_clean_anchors()
                return

        rng = np.random.default_rng(42)
        n = 150
        lat = rng.uniform(31.5, 33.5, n)
        lon = rng.uniform(34.5, 36.0, n)
        alt = rng.uniform(2000, 11000, n)
        dt = 0.2 * (lat - 32.0) + rng.normal(0, 0.5, n)
        du = rng.normal(0, 1.5, n)
        dv = rng.normal(0, 1.5, n)
        cluster = np.zeros(n, dtype=int)
        cluster[n // 2 :] = 1
        is_outlier = np.zeros(n, dtype=bool)
        is_outlier[:5] = True
        dt[:5] += 45.0

        self.df = pd.DataFrame(
            {
                "lat": lat,
                "lon": lon,
                "alt_clamped": alt,
                "cluster": cluster,
                "is_outlier": is_outlier,
                "delta_temp_c": dt,
                "delta_u_wind": du,
                "delta_v_wind": dv,
            }
        )
        self.used_synthetic = True
        self.csv_source_name = "Synthetic Fallback"
        self._rebuild_clean_anchors()

    def _rebuild_clean_anchors(self) -> None:
        assert self.df is not None
        self.df_clean = self.df.loc[~self.df["is_outlier"]].copy()
        counts = self.df_clean["cluster"].value_counts()
        valid_clusters = counts[counts >= MIN_CLUSTER_SIZE].index
        src = self.df_clean[self.df_clean["cluster"].isin(valid_clusters)].copy()
        if len(src) < 3:
            src = self.df_clean.copy()

        cols = ["lat", "lon", "alt_clamped", *TARGET_COLS]
        self.anchors_df = (
            src.groupby("cluster", as_index=False)[cols]
            .mean()
            .sort_values("cluster")
            .reset_index(drop=True)
        )
        self.anchor_coords = self.anchors_df[["lat", "lon", "alt_clamped"]].to_numpy(
            dtype=float
        )

    def _current_target(self) -> str:
        if hasattr(self, "target_combo"):
            return self.target_combo.currentText()
        return "delta_temp_c"

    def _fit_local_kriging(self, target: str) -> OrdinaryKriging:
        assert self.anchors_df is not None and self.anchor_coords is not None
        vals = self.anchors_df[target].to_numpy(dtype=float)
        model = OrdinaryKriging(config=self.kriging_config)
        model.fit(self.anchor_coords, vals)
        return model

    def _resolve_kriging_model(self, target: str) -> tuple[OrdinaryKriging, str]:
        assert self.anchor_coords is not None and self.anchors_df is not None
        key_map = {
            "delta_temp_c": "kriging_temp",
            "delta_u_wind": "kriging_u",
            "delta_v_wind": "kriging_v",
        }
        bundle_key = key_map.get(target)
        if (
            self.chk_use_pkl.isChecked()
            and isinstance(self.saved_models_bundle, dict)
            and bundle_key in self.saved_models_bundle
        ):
            candidate = self.saved_models_bundle[bundle_key]
            if hasattr(candidate, "predict"):
                anchor_vals = self.anchors_df[target].to_numpy(dtype=float)
                preds = np.array(
                    [float(candidate.predict(pt)[0]) for pt in self.anchor_coords],
                    dtype=float,
                )
                mae_on_anchors = float(np.mean(np.abs(preds - anchor_vals)))
                scale_span = max(float(np.ptp(anchor_vals)), 1.0)
                if mae_on_anchors <= max(2.5, 0.5 * scale_span):
                    return candidate, f"pkl:{bundle_key}"
                self._log(
                    f"אזהרה: {bundle_key} מ-pkl לא תואם לעוגנים (MAE={mae_on_anchors:.2f}); fit מקומי."
                )
        return self._fit_local_kriging(target), "local_fit"

    def _init_ui(self) -> None:
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        control_panel = QFrame()
        control_panel.setFixedWidth(395)
        control_panel.setStyleSheet(
            "background-color: #1e1e2f; color: #ffffff; border-radius: 8px; padding: 10px;"
        )
        cp_layout = QVBoxLayout(control_panel)

        title_lbl = QLabel("<b>VORTEX Verification GUI (No CatBoost)</b>")
        title_lbl.setStyleSheet("font-size: 15px; color: #4da6ff;")
        cp_layout.addWidget(title_lbl)

        assert self.df is not None and self.df_clean is not None and self.anchors_df is not None
        bundle_status = "loaded" if self.saved_models_bundle is not None else "missing"
        cluster_ids = ", ".join(str(int(c)) for c in self.anchors_df["cluster"].tolist())
        meta_lbl = QLabel(
            f"מקור: {self.csv_source_name}\n"
            f"שורות: {len(self.df)} | נקיות: {len(self.df_clean)} | חריגים: {int(self.df['is_outlier'].sum())}\n"
            f"עוגנים נקיים (size>={MIN_CLUSTER_SIZE}): {len(self.anchors_df)} [{cluster_ids}]\n"
            f"Cache: {self.cache_count} | Models pkl: {bundle_status}"
        )
        meta_lbl.setStyleSheet("font-size: 11px; color: #cbd5e1;")
        cp_layout.addWidget(meta_lbl)

        self.target_combo = QComboBox()
        self.target_combo.addItems(TARGET_COLS)
        self.target_combo.setStyleSheet(
            "background-color: #111827; color: #f8fafc; padding: 6px; border-radius: 4px;"
        )
        self.target_combo.currentTextChanged.connect(self._on_target_changed)
        cp_layout.addWidget(QLabel("משתנה Delta לבדיקה:"))
        cp_layout.addWidget(self.target_combo)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(
            [
                "Kriging + Local Field (30 pts)",
                "Pure 4 Anchors (Strict)",
                "Global (lon/lat)",
            ]
        )
        self.mode_combo.setStyleSheet(
            "background-color: #111827; color: #f8fafc; padding: 6px; border-radius: 4px;"
        )
        self.mode_combo.currentTextChanged.connect(self._on_target_changed)
        cp_layout.addWidget(QLabel("מצב מפה וצפיפות:"))
        cp_layout.addWidget(self.mode_combo)

        self.chk_outliers = QCheckBox("הצג חריגים (is_outlier == True)")
        self.chk_outliers.setChecked(True)
        self.chk_outliers.stateChanged.connect(self._on_target_changed)
        cp_layout.addWidget(self.chk_outliers)

        self.chk_use_pkl = QCheckBox("נסה לטעון מודלים שמורים מ-kriging_models.pkl")
        self.chk_use_pkl.setChecked(False)
        self.chk_use_pkl.stateChanged.connect(self._on_target_changed)
        cp_layout.addWidget(self.chk_use_pkl)

        self.status_lbl = QLabel("מצב: נתוני Delta + חריגים נטענו")
        self.status_lbl.setStyleSheet("font-size: 12px; color: #a6b0cf;")
        cp_layout.addWidget(self.status_lbl)

        self.btn_next = QPushButton("שלב 1: Z-Score Normalization")
        self.btn_next.setStyleSheet(
            "background-color: #3b82f6; color: white; padding: 10px; font-weight: bold; border-radius: 5px;"
        )
        self.btn_next.clicked.connect(self._next_step)
        cp_layout.addWidget(self.btn_next)

        self.btn_toggle_var = QPushButton("הצג מפת שונות (Variance Map)")
        self.btn_toggle_var.setEnabled(False)
        self.btn_toggle_var.setStyleSheet(
            "background-color: #0f766e; color: white; padding: 8px; border-radius: 5px;"
        )
        self.btn_toggle_var.clicked.connect(self._toggle_variance_map)
        cp_layout.addWidget(self.btn_toggle_var)

        self.btn_metrics = QPushButton("חשב LOOCV + Clean Sample (n=200)")
        self.btn_metrics.setStyleSheet(
            "background-color: #4f46e5; color: white; padding: 8px; border-radius: 5px;"
        )
        self.btn_metrics.clicked.connect(self._run_metrics_report)
        cp_layout.addWidget(self.btn_metrics)

        self.btn_reset = QPushButton("איפוס מלא")
        self.btn_reset.setStyleSheet(
            "background-color: #374151; color: white; padding: 8px; border-radius: 5px;"
        )
        self.btn_reset.clicked.connect(self._reset)
        cp_layout.addWidget(self.btn_reset)

        cp_layout.addWidget(QLabel("יומן ביצוע ומדדים:"))
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet(
            "background-color: #111827; color: #10b981; font-family: monospace; font-size: 11px;"
        )
        cp_layout.addWidget(self.log_box)

        main_layout.addWidget(control_panel, stretch=0)

        self.fig = Figure(facecolor="#ffffff", constrained_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumWidth(520)

        gs = self.fig.add_gridspec(1, 2, width_ratios=[28, 1], wspace=0.05)
        self.ax = self.fig.add_subplot(gs[0, 0])
        self.cax = self.fig.add_subplot(gs[0, 1])

        main_layout.addWidget(self.canvas, stretch=1)

        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self._animate_mean_shift_frame)

        self._plot_raw_deltas()
        self._log(
            f"נטען מקור: {self.csv_source_name} (synthetic={self.used_synthetic}, "
            f"anchor_count={len(self.anchors_df)})."
        )

    def _log(self, text: str) -> None:
        self.log_box.append(f"> {text}")

    def _prepare_plot_axes(self, show_colorbar: bool) -> None:
        self.ax.clear()
        self.ax.set_box_aspect(None)
        self.ax.set_aspect("auto")
        if self.cax is not None:
            self.cax.clear()
            self.cax.set_visible(show_colorbar)
        self.cbar = None

    def _set_colorbar(self, mappable, label: str) -> None:
        if self.cax is None:
            return
        self.cax.set_visible(True)
        self.cbar = self.fig.colorbar(mappable, cax=self.cax)
        self.cbar.set_label(label, color="#0f172a", fontweight="bold")
        self.cbar.ax.tick_params(colors="#0f172a")

    def _style_light_axes(self, title: str, xlabel: str, ylabel: str) -> None:
        self.ax.set_facecolor("#f8fafc")
        self.ax.grid(True, linestyle="--", alpha=0.45, color="#94a3b8")
        self.ax.set_title(title, color="#0f172a", fontsize=13, fontweight="bold", pad=10)
        self.ax.set_xlabel(xlabel, color="#0f172a", fontsize=10, fontweight="bold")
        self.ax.set_ylabel(ylabel, color="#0f172a", fontsize=10, fontweight="bold")
        self.ax.tick_params(colors="#0f172a")

    def _is_normalized_mode(self) -> bool:
        mode = self.mode_combo.currentText() if hasattr(self, "mode_combo") else ""
        return not mode.startswith("Global")

    def _compute_bounds(self, df: pd.DataFrame) -> tuple[float, float, float, float]:
        mode = self.mode_combo.currentText() if hasattr(self, "mode_combo") else ""
        if mode.startswith("Global"):
            return (
                float(df["lon"].min()),
                float(df["lon"].max()),
                float(df["lat"].min()),
                float(df["lat"].max()),
            )
        lon_min, lon_max = np.percentile(df["lon"], [5.0, 95.0])
        lat_min, lat_max = np.percentile(df["lat"], [5.0, 95.0])
        pad_lon = max((lon_max - lon_min) * 0.12, 2.0)
        pad_lat = max((lat_max - lat_min) * 0.12, 2.0)
        return (
            float(lon_min - pad_lon),
            float(lon_max + pad_lon),
            float(lat_min - pad_lat),
            float(lat_max + pad_lat),
        )

    def _project_xy(
        self, lon: np.ndarray, lat: np.ndarray, bounds: tuple[float, float, float, float]
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        if self._is_normalized_mode():
            lon_min, lon_max, lat_min, lat_max = bounds
            x = (lon - lon_min) / max(lon_max - lon_min, 1e-6) * 100.0
            y = (lat - lat_min) / max(lat_max - lat_min, 1e-6) * 100.0
            return x, y, "Normalized X (0-100)", "Normalized Y (0-100)"
        return lon, lat, "Longitude (°E)", "Latitude (°N)"

    def _on_target_changed(self) -> None:
        if self.current_step == 0:
            self._plot_raw_deltas()
        elif self.current_step == 3:
            self._plot_anchor_points()
        elif self.current_step == 4:
            self._plot_kriging_surface()

    def _plot_raw_deltas(self) -> None:
        assert self.df is not None
        target = self._current_target()
        self._prepare_plot_axes(show_colorbar=True)

        clean = self.df.loc[~self.df["is_outlier"]]
        outliers = self.df.loc[self.df["is_outlier"]]
        bounds = self._compute_bounds(clean if len(clean) > 0 else self.df)

        x_clean, y_clean, xlabel, ylabel = self._project_xy(
            clean["lon"].to_numpy(dtype=float),
            clean["lat"].to_numpy(dtype=float),
            bounds,
        )
        sc = self.ax.scatter(
            x_clean,
            y_clean,
            c=clean[target].to_numpy(dtype=float),
            cmap="Spectral_r",
            s=45,
            edgecolors="#111827",
            linewidths=0.6,
            alpha=0.9,
            label=f"Clean ({len(clean)})",
        )
        if self.chk_outliers.isChecked() and len(outliers) > 0:
            x_out, y_out, _, _ = self._project_xy(
                outliers["lon"].to_numpy(dtype=float),
                outliers["lat"].to_numpy(dtype=float),
                bounds,
            )
            self.ax.scatter(
                x_out,
                y_out,
                facecolors="none",
                edgecolors="#dc2626",
                s=85,
                linewidths=1.4,
                label=f"Outliers ({len(outliers)})",
            )

        if self._is_normalized_mode():
            self.ax.set_xlim(0, 100)
            self.ax.set_ylim(0, 100)
        else:
            self.ax.set_xlim(bounds[0], bounds[1])
            self.ax.set_ylim(bounds[2], bounds[3])

        self._style_light_axes(
            f"1. AMDAR vs Open-Meteo ({target}) + Outliers", xlabel, ylabel
        )
        self.ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#0f172a")
        self._set_colorbar(sc, target)
        self.canvas.draw_idle()

    def _next_step(self) -> None:
        assert self.df_clean is not None
        if self.current_step == 0:
            cols = ["lat", "lon", "alt_clamped", *TARGET_COLS]
            X = self.df_clean[cols].to_numpy(dtype=float)
            self.scaled_data = self.clusterer.scaler.fit_transform(X)
            self.current_step = 1
            self.status_lbl.setText("מצב: Z-Score הושלם על נתונים נקיים")
            self.btn_next.setText("שלב 2: אנימציית Mean Shift")
            self._plot_scaled_data()

        elif self.current_step == 1:
            self.btn_next.setEnabled(False)
            self.status_lbl.setText("מצב: Mean Shift מתכנס...")
            self._prepare_trajectories()
            self.anim_frame = 0
            self.anim_timer.stop()
            self.anim_timer.start(110)

        elif self.current_step == 2:
            self.current_step = 3
            self.status_lbl.setText("מצב: עוגנים נקיים (size>=2) מוכנים")
            self.btn_next.setText("שלב 3: משטח Kriging")
            self._plot_anchor_points()

        elif self.current_step == 3:
            self.current_step = 4
            self.show_variance_map = False
            self.btn_toggle_var.setEnabled(True)
            self.status_lbl.setText("מצב: משטח Kriging הופק")
            self.btn_next.setText("התחל מחדש (Restart)")
            self._plot_kriging_surface()

        elif self.current_step == 4:
            self._reset()

    def _plot_scaled_data(self) -> None:
        assert self.df_clean is not None and self.scaled_data is not None
        target = self._current_target()
        t_idx = 3 + TARGET_COLS.index(target)

        self._prepare_plot_axes(show_colorbar=True)
        sc = self.ax.scatter(
            self.scaled_data[:, 1],
            self.scaled_data[:, 0],
            c=self.scaled_data[:, t_idx],
            cmap="Spectral_r",
            s=40,
            edgecolors="#111827",
            linewidths=0.5,
            alpha=0.9,
        )
        self.ax.axhline(0, color="#64748b", linestyle=":", linewidth=1)
        self.ax.axvline(0, color="#64748b", linestyle=":", linewidth=1)
        self._style_light_axes("2. Scaled Clean Space (Z-Score)", "Z(lon)", "Z(lat)")
        self._set_colorbar(sc, f"Z({target})")
        self.canvas.draw_idle()
        self._log(f"נורמליזציה בוצעה על {len(self.df_clean)} שורות נקיות.")

    def _prepare_trajectories(self) -> None:
        assert self.df_clean is not None and self.anchors_df is not None
        cols = ["lat", "lon", "alt_clamped", *TARGET_COLS]
        X = self.df_clean[cols].to_numpy(dtype=float)
        labels = self.clusterer.fit_predict(X)
        self.df_clean = self.df_clean.copy()
        self.df_clean["ms_label"] = labels

        uniq, cnts = np.unique(labels, return_counts=True)
        self.ms_label_counts_txt = ", ".join(f"{int(k)}:{int(v)}" for k, v in zip(uniq, cnts))
        self._log(
            f"Mean Shift labels (n_clusters={len(uniq)}, bandwidth={self.clusterer.config.bandwidth}): "
            f"{self.ms_label_counts_txt[:180]}"
        )

        scaled_pts = getattr(self.clusterer, "last_scaled_data", None)
        if scaled_pts is None:
            scaled_pts = self.clusterer.scaler.transform(X)
        self.scaled_data = np.asarray(scaled_pts, dtype=float)

        anchor_X = self.anchors_df[cols].to_numpy(dtype=float)
        scaled_anchors = self.clusterer.scaler.transform(anchor_X)

        dists = np.linalg.norm(
            self.scaled_data[:, None, :] - scaled_anchors[None, :, :], axis=2
        )
        nearest = np.argmin(dists, axis=1)

        self.shift_trajectories = [
            np.linspace(pt, scaled_anchors[nearest[i]], self.max_anim_frames)
            for i, pt in enumerate(self.scaled_data)
        ]
        self._log(
            f"הוכנו {len(self.shift_trajectories)} מסלולים ל-{len(scaled_anchors)} עוגנים נקיים."
        )

    def _animate_mean_shift_frame(self) -> None:
        if self.anim_frame >= self.max_anim_frames or not self.shift_trajectories:
            self.anim_timer.stop()
            self.current_step = 2
            self.btn_next.setEnabled(True)
            self.btn_next.setText("הצג עוגנים נקיים")
            self._log("אנימציית Mean Shift הסתיימה.")
            return

        if self.anim_frame == 0:
            self._prepare_plot_axes(show_colorbar=False)
            all_pts = np.vstack(self.shift_trajectories)
            self.ax.set_xlim(all_pts[:, 1].min() - 0.3, all_pts[:, 1].max() + 0.3)
            self.ax.set_ylim(all_pts[:, 0].min() - 0.3, all_pts[:, 0].max() + 0.3)
            self._style_light_axes(
                f"3. Mean Shift Convergence ({self.anim_frame + 1}/{self.max_anim_frames})",
                "Z(lon)",
                "Z(lat)",
            )
            self._anim_lines = [
                self.ax.plot([], [], color="#0284c7", alpha=0.2, linewidth=0.8)[0]
                for _ in self.shift_trajectories
            ]
            self._anim_scatter = self.ax.scatter(
                [], [], color="#dc2626", edgecolors="#111827", linewidths=0.5, s=28, alpha=0.85
            )

        curr_pts = np.array([traj[self.anim_frame] for traj in self.shift_trajectories])
        for line, traj in zip(self._anim_lines, self.shift_trajectories):
            line.set_data(traj[: self.anim_frame + 1, 1], traj[: self.anim_frame + 1, 0])
        self._anim_scatter.set_offsets(np.column_stack([curr_pts[:, 1], curr_pts[:, 0]]))
        self.ax.set_title(
            f"3. Mean Shift Convergence ({self.anim_frame + 1}/{self.max_anim_frames})",
            color="#0f172a",
            fontsize=13,
            fontweight="bold",
        )
        self.canvas.draw_idle()
        self.anim_frame += 1

    def _plot_anchor_points(self) -> None:
        assert self.df_clean is not None and self.anchors_df is not None
        target = self._current_target()

        self._prepare_plot_axes(show_colorbar=True)
        bounds = self._compute_bounds(self.df_clean)

        x_clean, y_clean, xlabel, ylabel = self._project_xy(
            self.df_clean["lon"].to_numpy(dtype=float),
            self.df_clean["lat"].to_numpy(dtype=float),
            bounds,
        )
        self.ax.scatter(x_clean, y_clean, color="#94a3b8", s=20, alpha=0.35, label="Clean Rows")

        x_anc, y_anc, _, _ = self._project_xy(
            self.anchors_df["lon"].to_numpy(dtype=float),
            self.anchors_df["lat"].to_numpy(dtype=float),
            bounds,
        )
        anchor_vals = self.anchors_df[target].to_numpy(dtype=float)
        sc = self.ax.scatter(
            x_anc,
            y_anc,
            c=anchor_vals,
            cmap="Spectral_r",
            s=220,
            edgecolors="#111827",
            linewidths=1.4,
            label=f"Clean Anchors (n={len(self.anchors_df)})",
        )
        for i, (_, row) in enumerate(self.anchors_df.iterrows()):
            self.ax.annotate(
                f"C{int(row['cluster'])} ({row[target]:.2f})",
                (x_anc[i], y_anc[i]),
                textcoords="offset points",
                xytext=(8, 8),
                color="#0f172a",
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#334155", alpha=0.92),
            )

        if self._is_normalized_mode():
            self.ax.set_xlim(0, 100)
            self.ax.set_ylim(0, 100)
        else:
            self.ax.set_xlim(bounds[0], bounds[1])
            self.ax.set_ylim(bounds[2], bounds[3])

        self._style_light_axes(f"4. Clean Anchor Points ({target})", xlabel, ylabel)
        self.ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#0f172a")
        self._set_colorbar(sc, target)
        self.canvas.draw_idle()

    def _toggle_variance_map(self) -> None:
        self.show_variance_map = not self.show_variance_map
        self.btn_toggle_var.setText(
            "הצג משטח Delta" if self.show_variance_map else "הצג מפת שונות (Variance Map)"
        )
        if self.current_step == 4:
            self._plot_kriging_surface()

    def _plot_kriging_surface(self) -> None:
        assert (
            self.df_clean is not None
            and self.anchors_df is not None
            and self.anchor_coords is not None
        )
        target = self._current_target()
        model, src_tag = self._resolve_kriging_model(target)
        bounds = self._compute_bounds(self.df_clean)
        mean_alt = float(np.mean(self.anchor_coords[:, 2]))

        grid_lon, grid_lat = np.meshgrid(
            np.linspace(bounds[0], bounds[1], 80),
            np.linspace(bounds[2], bounds[3], 80),
        )
        grid_x, grid_y, xlabel, ylabel = self._project_xy(grid_lon, grid_lat, bounds)

        x_anc, y_anc, _, _ = self._project_xy(
            self.anchors_df["lon"].to_numpy(dtype=float),
            self.anchors_df["lat"].to_numpy(dtype=float),
            bounds,
        )
        anchor_vals = self.anchors_df[target].to_numpy(dtype=float)

        sample_df = self.df_clean.sample(n=min(35, len(self.df_clean)), random_state=42)
        x_s, y_s, _, _ = self._project_xy(
            sample_df["lon"].to_numpy(dtype=float),
            sample_df["lat"].to_numpy(dtype=float),
            bounds,
        )
        sample_vals = sample_df[target].to_numpy(dtype=float)

        mode = self.mode_combo.currentText() if hasattr(self, "mode_combo") else ""

        self._prepare_plot_axes(show_colorbar=True)

        if self.show_variance_map:
            grid_var = np.zeros_like(grid_lon, dtype=float)
            for r in range(grid_lon.shape[0]):
                for c in range(grid_lon.shape[1]):
                    pt = np.array([grid_lat[r, c], grid_lon[r, c], mean_alt], dtype=float)
                    _, var = model.predict(pt)
                    grid_var[r, c] = float(var)
            layer = grid_var
            cmap = "magma"
            cbar_label = "Kriging Variance"
            title = f"Kriging Variance Map ({target}) [{src_tag}]"
            cf = self.ax.contourf(grid_x, grid_y, layer, levels=16, cmap=cmap, alpha=0.92)
            self.ax.contour(grid_x, grid_y, layer, levels=12, colors="#f8fafc", linewidths=0.35, alpha=0.45)
        elif mode.startswith("Kriging + Local Field"):
            src_x = np.concatenate([x_anc, x_s])
            src_y = np.concatenate([y_anc, y_s])
            src_v = np.concatenate([anchor_vals, sample_vals])
            layer = _idw_surface(src_x, src_y, src_v, grid_x, grid_y, power=2.2, smoothing=18.0)
            cmap = "Spectral_r"
            cbar_label = f"Estimated {target} (Local Field)"
            title = f"Kriging + Local Field ({target}, n={len(src_v)})"
            cf = self.ax.contourf(grid_x, grid_y, layer, levels=16, cmap=cmap, alpha=0.94)
            self.ax.contour(grid_x, grid_y, layer, levels=16, colors="#1f2937", linewidths=0.3, alpha=0.35)
        else:
            grid_val = np.zeros_like(grid_lon, dtype=float)
            for r in range(grid_lon.shape[0]):
                for c in range(grid_lon.shape[1]):
                    pt = np.array([grid_lat[r, c], grid_lon[r, c], mean_alt], dtype=float)
                    pred, _ = model.predict(pt)
                    grid_val[r, c] = float(pred)
            layer = grid_val
            cmap = "Spectral_r"
            cbar_label = f"Estimated {target} (via Kriging)"
            title = f"Kriging Model in Action ({target}) [{src_tag}]"
            cf = self.ax.contourf(grid_x, grid_y, layer, levels=16, cmap=cmap, alpha=0.94)
            self.ax.contour(grid_x, grid_y, layer, levels=16, colors="#1f2937", linewidths=0.3, alpha=0.35)

        self.ax.scatter(
            x_s,
            y_s,
            c=sample_vals if not self.show_variance_map else "#f8fafc",
            cmap="Spectral_r" if not self.show_variance_map else None,
            edgecolors="#111827",
            s=46,
            linewidths=0.9,
            alpha=0.85,
            zorder=4,
            label="Sample Flights",
        )
        self.ax.scatter(
            x_anc,
            y_anc,
            c=anchor_vals if not self.show_variance_map else "#facc15",
            cmap="Spectral_r" if not self.show_variance_map else None,
            s=140,
            edgecolors="#111827",
            linewidths=1.5,
            zorder=5,
            label="Clean Anchors",
        )

        if self._is_normalized_mode():
            self.ax.set_xlim(0, 100)
            self.ax.set_ylim(0, 100)
        else:
            self.ax.set_xlim(bounds[0], bounds[1])
            self.ax.set_ylim(bounds[2], bounds[3])

        self._style_light_axes(title, xlabel, ylabel)
        self.ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#0f172a")
        self._set_colorbar(cf, cbar_label)
        self.canvas.draw_idle()

        self._log(
            f"{title}: range=[{layer.min():.2f}, {layer.max():.2f}], mean={layer.mean():.3f}"
        )

    def _run_metrics_report(self) -> None:
        assert (
            self.df_clean is not None
            and self.anchors_df is not None
            and self.anchor_coords is not None
        )
        coords = self.anchor_coords
        sample_df = self.df_clean.sample(n=min(200, len(self.df_clean)), random_state=42)
        sample_coords = sample_df[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)

        self._log("=== LOOCV (Clean Anchors) & Sample(n=200) ===")
        for col in TARGET_COLS:
            vals = self.anchors_df[col].to_numpy(dtype=float)
            n = len(vals)
            loocv_preds = np.empty(n, dtype=float)
            for i in range(n):
                mask = np.arange(n) != i
                m = OrdinaryKriging(config=self.kriging_config)
                m.fit(coords[mask], vals[mask])
                loocv_preds[i] = float(m.predict(coords[i])[0])

            loocv_mae = float(np.mean(np.abs(loocv_preds - vals)))

            full_m = OrdinaryKriging(config=self.kriging_config)
            full_m.fit(coords, vals)
            s_preds = np.array([float(full_m.predict(c)[0]) for c in sample_coords])
            s_mae = float(
                np.mean(np.abs(s_preds - sample_df[col].to_numpy(dtype=float)))
            )
            self._log(f"{col}: LOOCV MAE={loocv_mae:.2f} | Sample MAE={s_mae:.2f}")

    def _reset(self) -> None:
        self.anim_timer.stop()
        self.current_step = 0
        self.show_variance_map = False
        self.btn_next.setEnabled(True)
        self.btn_next.setText("שלב 1: Z-Score Normalization")
        self.btn_toggle_var.setEnabled(False)
        self.btn_toggle_var.setText("הצג מפת שונות (Variance Map)")
        self.status_lbl.setText("מצב: נתוני Delta + חריגים נטענו")
        self.log_box.clear()
        self._plot_raw_deltas()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VortexDeltaPipelineGUI()
    window.show()
    sys.exit(app.exec_())