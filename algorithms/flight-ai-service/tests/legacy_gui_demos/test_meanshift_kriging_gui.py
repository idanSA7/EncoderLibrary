from __future__ import annotations

import json
import sys
from pathlib import Path

# הוספת תיקיית השורש של השירות ל-sys.path כדי שהייבוא של app יעבוד מכל מקום
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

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
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.kriging.config import KrigingConfig
from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.mean_shift.config import MeanShiftConfig

TESTS_DIR = Path(__file__).resolve().parent
CSV_PATH = TESTS_DIR / "amdar_delta_clustered.csv"
CACHE_PATH = TESTS_DIR / "weather_api_upper_cache.json"

TARGET_COLS = ["delta_temp_c", "delta_u_wind", "delta_v_wind"]
MIN_CLUSTER_SIZE = 2


class VortexDeltaPipelineGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VORTEX - Delta, Mean Shift & Kriging Verification GUI")
        self.setGeometry(80, 80, 1320, 840)

        self.clusterer = FlightMeanShiftClusterer(
            config=MeanShiftConfig(bandwidth=0.85)
        )
        self.kriging = OrdinaryKriging(
            config=KrigingConfig(
                default_range_a=40.0,
                default_sill_c=0.5,
                min_variance_floor=1e-4,
            )
        )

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
        self._anim_lines = []
        self._anim_scatter = None

        self.cache_count = self._load_cache_count()
        self._load_dataset()
        self._init_ui()

    def _load_cache_count(self) -> int:
        if not CACHE_PATH.exists():
            return 0
        try:
            data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            return len(data) if isinstance(data, dict) else 0
        except Exception:
            return 0

    def _load_dataset(self) -> None:
        if CSV_PATH.exists():
            df = pd.read_csv(CSV_PATH)
            required = {"lat", "lon", "alt_clamped", "cluster", *TARGET_COLS}
            if required.issubset(df.columns):
                self.df = df.copy()
                if "is_outlier" not in self.df.columns:
                    self.df["is_outlier"] = (
                        self.df["delta_temp_c"].abs().gt(30.0)
                        | self.df["delta_u_wind"].abs().gt(25.0)
                        | self.df["delta_v_wind"].abs().gt(25.0)
                    )
                self.df["is_outlier"] = self.df["is_outlier"].astype(bool)
                self.used_synthetic = False
                self._rebuild_clean_anchors()
                return

        # Fallback סינתטי אם הקובץ לא קיים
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

        self.df = pd.DataFrame({
            "lat": lat,
            "lon": lon,
            "alt_clamped": alt,
            "cluster": cluster,
            "is_outlier": is_outlier,
            "delta_temp_c": dt,
            "delta_u_wind": du,
            "delta_v_wind": dv,
        })
        self.used_synthetic = True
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
        return self.target_combo.currentText() if hasattr(self, "target_combo") else "delta_temp_c"

    def _init_ui(self) -> None:
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        control_panel = QFrame()
        control_panel.setFixedWidth(380)
        control_panel.setStyleSheet(
            "background-color: #1e1e2f; color: #ffffff; border-radius: 8px; padding: 10px;"
        )
        cp_layout = QVBoxLayout(control_panel)

        title_lbl = QLabel("<b>VORTEX Verification GUI (No CatBoost)</b>")
        title_lbl.setStyleSheet("font-size: 15px; color: #4da6ff;")
        cp_layout.addWidget(title_lbl)

        assert self.df is not None and self.df_clean is not None and self.anchors_df is not None
        source_txt = "Synthetic Fallback" if self.used_synthetic else "amdar_delta_clustered.csv"
        meta_lbl = QLabel(
            f"מקור: {source_txt}\n"
            f"שורות: {len(self.df)} | נקיות: {len(self.df_clean)} | חריגים: {int(self.df['is_outlier'].sum())}\n"
            f"עוגנים נקיים (size>=2): {len(self.anchors_df)} | Cache: {self.cache_count}"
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

        self.chk_outliers = QCheckBox("הצג חריגים (is_outlier == True)")
        self.chk_outliers.setChecked(True)
        self.chk_outliers.stateChanged.connect(self._on_target_changed)
        cp_layout.addWidget(self.chk_outliers)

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

        main_layout.addWidget(control_panel)

        self.fig = Figure(facecolor="#0f172a")
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        main_layout.addWidget(self.canvas)

        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self._animate_mean_shift_frame)

        self._plot_raw_deltas()
        self._log("מוכן להצגה. לא מחובר ל-CatBoost.")

    def _log(self, text: str) -> None:
        self.log_box.append(f"> {text}")

    def _clear_colorbar(self) -> None:
        if self.cbar is not None:
            try:
                self.cbar.remove()
            except Exception:
                pass
            self.cbar = None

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
        self.ax.clear()
        self._clear_colorbar()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

        clean = self.df.loc[~self.df["is_outlier"]]
        outliers = self.df.loc[self.df["is_outlier"]]

        sc = self.ax.scatter(
            clean["lon"],
            clean["lat"],
            c=clean[target],
            cmap="plasma",
            s=32,
            alpha=0.75,
            label=f"Clean ({len(clean)})",
        )
        if self.chk_outliers.isChecked() and len(outliers) > 0:
            self.ax.scatter(
                outliers["lon"],
                outliers["lat"],
                facecolors="none",
                edgecolors="#f43f5e",
                s=70,
                linewidths=1.2,
                label=f"Outliers ({len(outliers)})",
            )

        self.ax.set_title(
            f"1. AMDAR vs Open-Meteo ({target}) + Outliers",
            color="#f8fafc",
            fontsize=13,
            pad=10,
        )
        self.ax.set_xlabel("Longitude (°E)", color="#94a3b8")
        self.ax.set_ylabel("Latitude (°N)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")

        self.cbar = self.fig.colorbar(sc, ax=self.ax)
        self.cbar.set_label(target, color="#94a3b8")
        self.cbar.ax.yaxis.set_tick_params(color="#94a3b8")
        self.cbar.ax.tick_params(labelsize=9, labelcolor="#94a3b8")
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

        self.ax.clear()
        self._clear_colorbar()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")
        self.ax.scatter(
            self.scaled_data[:, 1],
            self.scaled_data[:, 0],
            c=self.scaled_data[:, t_idx],
            cmap="coolwarm",
            s=30,
            alpha=0.8,
        )
        self.ax.axhline(0, color="#64748b", linestyle=":", linewidth=1)
        self.ax.axvline(0, color="#64748b", linestyle=":", linewidth=1)
        self.ax.set_title("2. Scaled Clean Space (Z-Score)", color="#f8fafc", fontsize=13)
        self.ax.tick_params(colors="#94a3b8")
        self.canvas.draw_idle()
        self._log(f"נורמליזציה בוצעה על {len(self.df_clean)} שורות נקיות.")

    def _prepare_trajectories(self) -> None:
        assert self.df_clean is not None and self.anchors_df is not None
        cols = ["lat", "lon", "alt_clamped", *TARGET_COLS]
        X = self.df_clean[cols].to_numpy(dtype=float)
        labels = self.clusterer.fit_predict(X)
        self.df_clean = self.df_clean.copy()
        self.df_clean["ms_label"] = labels

        scaled_pts = getattr(self.clusterer, "last_scaled_data", None)
        if scaled_pts is None:
            scaled_pts = self.clusterer.scaler.transform(X)
        self.scaled_data = np.asarray(scaled_pts, dtype=float)

        anchor_X = self.anchors_df[cols].to_numpy(dtype=float)
        scaled_anchors = self.clusterer.scaler.transform(anchor_X)

        # מיפוי כל נקודה נקייה לעוגן הנקי הקרוב ביותר במרחב המנורמל
        dists = np.linalg.norm(
            self.scaled_data[:, None, :] - scaled_anchors[None, :, :], axis=2
        )
        nearest = np.argmin(dists, axis=1)

        self.shift_trajectories = [
            np.linspace(pt, scaled_anchors[nearest[i]], self.max_anim_frames)
            for i, pt in enumerate(self.scaled_data)
        ]
        self._log(f"הוכנו {len(self.shift_trajectories)} מסלולים ל-{len(scaled_anchors)} עוגנים נקיים.")

    def _animate_mean_shift_frame(self) -> None:
        if self.anim_frame >= self.max_anim_frames or not self.shift_trajectories:
            self.anim_timer.stop()
            self.current_step = 2
            self.btn_next.setEnabled(True)
            self.btn_next.setText("הצג עוגנים נקיים")
            self._log("אנימציית Mean Shift הסתיימה.")
            return

        if self.anim_frame == 0:
            self.ax.clear()
            self._clear_colorbar()
            self.ax.set_facecolor("#1e293b")
            self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")
            all_pts = np.vstack(self.shift_trajectories)
            self.ax.set_xlim(all_pts[:, 1].min() - 0.3, all_pts[:, 1].max() + 0.3)
            self.ax.set_ylim(all_pts[:, 0].min() - 0.3, all_pts[:, 0].max() + 0.3)
            self._anim_lines = [
                self.ax.plot([], [], color="#38bdf8", alpha=0.2, linewidth=0.8)[0]
                for _ in self.shift_trajectories
            ]
            self._anim_scatter = self.ax.scatter([], [], color="#f43f5e", s=24, alpha=0.75)

        curr_pts = np.array([traj[self.anim_frame] for traj in self.shift_trajectories])
        for line, traj in zip(self._anim_lines, self.shift_trajectories):
            line.set_data(traj[: self.anim_frame + 1, 1], traj[: self.anim_frame + 1, 0])
        self._anim_scatter.set_offsets(np.column_stack([curr_pts[:, 1], curr_pts[:, 0]]))
        self.ax.set_title(
            f"3. Mean Shift Convergence ({self.anim_frame + 1}/{self.max_anim_frames})",
            color="#f8fafc",
            fontsize=13,
        )
        self.canvas.draw_idle()
        self.anim_frame += 1

    def _plot_anchor_points(self) -> None:
        assert self.df_clean is not None and self.anchors_df is not None
        target = self._current_target()

        self.ax.clear()
        self._clear_colorbar()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

        self.ax.scatter(
            self.df_clean["lon"],
            self.df_clean["lat"],
            color="#64748b",
            s=18,
            alpha=0.25,
            label="Clean Rows",
        )
        sc = self.ax.scatter(
            self.anchors_df["lon"],
            self.anchors_df["lat"],
            c=self.anchors_df[target],
            cmap="plasma",
            s=240,
            edgecolors="#ffffff",
            linewidth=2,
            label="Clean Anchors",
        )
        for _, row in self.anchors_df.iterrows():
            self.ax.annotate(
                f"C{int(row['cluster'])}\nΔ={row[target]:.2f}\nAlt={row['alt_clamped']:.0f}m",
                (row["lon"], row["lat"]),
                textcoords="offset points",
                xytext=(10, 8),
                color="#f8fafc",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="#1e1e2f", ec="#38bdf8", alpha=0.85),
            )

        self.ax.set_title(f"4. Clean Anchor Points ({target})", color="#f8fafc", fontsize=13)
        self.ax.tick_params(colors="#94a3b8")
        self.ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")
        self.cbar = self.fig.colorbar(sc, ax=self.ax)
        self.canvas.draw_idle()

    def _toggle_variance_map(self) -> None:
        self.show_variance_map = not self.show_variance_map
        self.btn_toggle_var.setText(
            "הצג משטח Delta" if self.show_variance_map else "הצג מפת שונות (Variance Map)"
        )
        if self.current_step == 4:
            self._plot_kriging_surface()

    def _plot_kriging_surface(self) -> None:
        assert self.df_clean is not None and self.anchors_df is not None and self.anchor_coords is not None
        target = self._current_target()
        vals = self.anchors_df[target].to_numpy(dtype=float)
        self.kriging.fit(self.anchor_coords, vals)

        lon_min, lon_max = float(self.df_clean["lon"].min()), float(self.df_clean["lon"].max())
        lat_min, lat_max = float(self.df_clean["lat"].min()), float(self.df_clean["lat"].max())
        mean_alt = float(np.mean(self.anchor_coords[:, 2]))

        grid_lon, grid_lat = np.meshgrid(
            np.linspace(lon_min, lon_max, 30),
            np.linspace(lat_min, lat_max, 30),
        )
        grid_val = np.zeros_like(grid_lon, dtype=float)
        grid_var = np.zeros_like(grid_lon, dtype=float)

        for r in range(grid_lon.shape[0]):
            for c in range(grid_lon.shape[1]):
                pt = np.array([grid_lat[r, c], grid_lon[r, c], mean_alt], dtype=float)
                pred, var = self.kriging.predict(pt)
                grid_val[r, c] = float(pred)
                grid_var[r, c] = float(var)

        self.ax.clear()
        self._clear_colorbar()
        self.ax.set_facecolor("#1e293b")

        layer = grid_var if self.show_variance_map else grid_val
        cmap = "magma" if self.show_variance_map else "viridis"
        title = (
            f"5. Kriging Variance Map ({target})"
            if self.show_variance_map
            else f"5. Kriging Delta Surface ({target})"
        )

        cf = self.ax.contourf(grid_lon, grid_lat, layer, levels=35, cmap=cmap, alpha=0.88)
        self.ax.scatter(
            self.anchors_df["lon"],
            self.anchors_df["lat"],
            c="#38bdf8",
            s=110,
            edgecolors="#ffffff",
            linewidth=1.5,
            zorder=5,
        )
        self.ax.set_title(title, color="#f8fafc", fontsize=13)
        self.ax.tick_params(colors="#94a3b8")
        self.cbar = self.fig.colorbar(cf, ax=self.ax)
        self.canvas.draw_idle()

        self._log(
            f"{title}: range=[{layer.min():.2f}, {layer.max():.2f}], mean={layer.mean():.3f}"
        )

    def _run_metrics_report(self) -> None:
        assert self.df_clean is not None and self.anchors_df is not None and self.anchor_coords is not None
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
                m = OrdinaryKriging(
                    config=KrigingConfig(
                        default_range_a=40.0,
                        default_sill_c=0.5,
                        min_variance_floor=1e-4,
                    )
                )
                m.fit(coords[mask], vals[mask])
                loocv_preds[i] = float(m.predict(coords[i])[0])

            loocv_mae = float(np.mean(np.abs(loocv_preds - vals)))

            full_m = OrdinaryKriging(
                config=KrigingConfig(
                    default_range_a=40.0,
                    default_sill_c=0.5,
                    min_variance_floor=1e-4,
                )
            )
            full_m.fit(coords, vals)
            s_preds = np.array([float(full_m.predict(c)[0]) for c in sample_coords])
            s_mae = float(np.mean(np.abs(s_preds - sample_df[col].to_numpy(dtype=float))))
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