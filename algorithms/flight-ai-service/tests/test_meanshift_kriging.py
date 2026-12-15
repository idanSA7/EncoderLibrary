import sys
from pathlib import Path

# הוספת תיקיית השורש של השירות ל-sys.path כדי שהייבוא של app יעבוד מכל מקום
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import matplotlib
matplotlib.use("Qt5Agg")

import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from app.core.kriging.config import KrigingConfig
from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.mean_shift.config import MeanShiftConfig


class testMeanshiftKriging(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VORTEX Navigation - Mean Shift & Kriging Test")
        self.setGeometry(100, 100, 1200, 780)

        # יצירת נתונים סינתטיים (8 ממדים: Lat, Lon, Alt, Temp, Pressure, Wind, Humidity, Delta)
        self.raw_data = self._generate_flight_data()
        self.clusterer = FlightMeanShiftClusterer(config=MeanShiftConfig(bandwidth=0.85))
        self.kriging = OrdinaryKriging(
            config=KrigingConfig(default_range_a=40.0, default_sill_c=0.5, min_variance_floor=1e-4)
        )

        # שלבי ה-Pipeline
        self.current_step = 0
        self.anim_frame = 0
        self.max_anim_frames = 12
        self.scaled_data = None
        self.anchor_points = None
        self.shift_trajectories = []
        self.cbar = None

        self._init_ui()

    def _generate_flight_data(self):
        np.random.seed(42)
        c1 = np.array([32.10, 34.80, 500, 25.0, 1013, 5.0, 60, 1.2]) + np.random.randn(25, 8) * [
            0.03, 0.03, 15, 0.5, 1.0, 0.5, 2.0, 0.15
        ]
        c2 = np.array([31.50, 34.70, 1200, 16.0, 890, 14.0, 40, 4.5]) + np.random.randn(25, 8) * [
            0.03, 0.03, 20, 0.6, 1.2, 0.8, 2.5, 0.2
        ]
        c3 = np.array([32.85, 35.20, 200, 29.0, 1020, 2.0, 85, 2.8]) + np.random.randn(25, 8) * [
            0.04, 0.04, 10, 0.4, 0.8, 0.3, 1.5, 0.18
        ]
        noise = np.array([
            [33.30, 35.60, 800, 12.0, 950, 22.0, 25, 8.5],
            [31.80, 35.10, 650, 22.0, 990, 8.0, 50, 3.1],
        ])
        return np.vstack([c1, c2, c3, noise])

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        control_panel = QFrame()
        control_panel.setFixedWidth(340)
        control_panel.setStyleSheet(
            "background-color: #1e1e2f; color: #ffffff; border-radius: 8px; padding: 10px;"
        )
        cp_layout = QVBoxLayout(control_panel)

        title_lbl = QLabel("<b>VORTEX AI Pipeline</b>")
        title_lbl.setStyleSheet("font-size: 16px; color: #4da6ff;")
        cp_layout.addWidget(title_lbl)

        self.status_lbl = QLabel("מצב: נתונים גולמיים נטענו")
        self.status_lbl.setStyleSheet("font-size: 13px; color: #a6b0cf;")
        cp_layout.addWidget(self.status_lbl)

        self.btn_next = QPushButton("התחל תהליך (Next Step)")
        self.btn_next.setStyleSheet(
            "background-color: #3b82f6; color: white; padding: 10px; font-weight: bold; border-radius: 5px;"
        )
        self.btn_next.clicked.connect(self._next_step)
        cp_layout.addWidget(self.btn_next)

        self.btn_reset = QPushButton("איפוס מלא")
        self.btn_reset.setStyleSheet(
            "background-color: #374151; color: white; padding: 8px; border-radius: 5px;"
        )
        self.btn_reset.clicked.connect(self._reset)
        cp_layout.addWidget(self.btn_reset)

        log_title = QLabel("יומן ביצוע (Pipeline Logs):")
        log_title.setStyleSheet("margin-top: 15px; font-weight: bold;")
        cp_layout.addWidget(log_title)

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

        self._plot_raw_data()

    def _log(self, text: str):
        self.log_box.append(f"> {text}")

    def _plot_raw_data(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

        sc = self.ax.scatter(
            self.raw_data[:, 1],
            self.raw_data[:, 0],
            c=self.raw_data[:, 7],
            cmap="plasma",
            s=65,
            edgecolors="#ffffff",
            alpha=0.9,
        )
        self.ax.set_title("1. Raw Flight Telemetry (MongoDB)", color="#f8fafc", fontsize=13, pad=10)
        self.ax.set_xlabel("Longitude (°E)", color="#94a3b8")
        self.ax.set_ylabel("Latitude (°N)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")

        if self.cbar is None:
            self.cbar = self.fig.colorbar(sc, ax=self.ax)
            self.cbar.set_label("Delta Error (Performance Shift)", color="#94a3b8")
            self.cbar.ax.yaxis.set_tick_params(color="#94a3b8")
            self.cbar.ax.tick_params(labelsize=9, labelcolor="#94a3b8")

        self.canvas.draw_idle()
        self._log(f"נטענו {len(self.raw_data)} דגימות טיסה בנות 8 ממדים.")

    def _next_step(self):
        if self.current_step == 0:
            self.scaled_data = self.clusterer.scaler.fit_transform(self.raw_data)
            self.current_step = 1
            self.status_lbl.setText("מצב: Z-score Normalization הושלמה")
            self.btn_next.setText("הרץ אנימציית Mean Shift")
            self._plot_scaled_data()

        elif self.current_step == 1:
            print("STEP 1 START", flush=True)
            self.btn_next.setEnabled(False)
            self.status_lbl.setText("מצב: Mean Shift מחפש צפיפויות...")
            print("BEFORE _prepare_trajectories", flush=True)
            self._prepare_trajectories()
            print("AFTER _prepare_trajectories", flush=True)
            self.anim_frame = 0
            self.anim_timer.stop()
            self.anim_timer.start(120)
            print("TIMER STARTED", flush=True)

        elif self.current_step == 2:
            self.current_step = 3
            self.status_lbl.setText("מצב: נקודות עוגן סופיות חולצו")
            self.btn_next.setText("פרוס שגיאות רציפות (Kriging)")
            self._plot_anchor_points()

        elif self.current_step == 3:
            self.current_step = 4
            self.status_lbl.setText("מצב: משטח Kriging הושלם לגריד הניווט")
            self.btn_next.setText("התהליך הושלם (Restart)")
            self._plot_kriging_surface()

        elif self.current_step == 4:
            self._reset()

    def _plot_scaled_data(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

        self.ax.scatter(
            self.scaled_data[:, 1],
            self.scaled_data[:, 0],
            c=self.scaled_data[:, 7],
            cmap="coolwarm",
            s=65,
            edgecolors="#ffffff",
            alpha=0.9,
        )
        self.ax.axhline(0, color="#64748b", linestyle=":", linewidth=1)
        self.ax.axvline(0, color="#64748b", linestyle=":", linewidth=1)
        self.ax.set_title(
            "2. Z-Score Space (μ=0, σ=1 Across All 8 Features)", color="#f8fafc", fontsize=13, pad=10
        )
        self.ax.set_xlabel("Scaled Longitude (Z-Score)", color="#94a3b8")
        self.ax.set_ylabel("Scaled Latitude (Z-Score)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.canvas.draw_idle()
        self._log("נורמליזציה בוצעה: כל 8 הממדים אוזנו ליחידות מידה שוות.")

    def _prepare_trajectories(self):
        print("INSIDE _prepare_trajectories -> calling fit_predict", flush=True)
        labels = self.clusterer.fit_predict(self.raw_data)
        print("fit_predict DONE", flush=True)

        scaled_data = getattr(self.clusterer, "last_scaled_data", None)
        if scaled_data is None:
            scaled_data = (
                self.scaled_data
                if self.scaled_data is not None
                else self.clusterer.scaler.transform(self.raw_data)
            )
        self.scaled_data = np.asarray(scaled_data)

        scaled_centers = getattr(self.clusterer, "scaled_cluster_centers_", None)
        if scaled_centers is None and hasattr(self.clusterer, "model") and hasattr(
            self.clusterer.model, "cluster_centers_"
        ):
            scaled_centers = self.clusterer.model.cluster_centers_
        scaled_centers = np.asarray(scaled_centers)

        anchor_points = getattr(self.clusterer, "cluster_centers_", None)
        if anchor_points is None:
            anchor_points = self.clusterer.scaler.inverse_transform(scaled_centers)
        self.anchor_points = np.asarray(anchor_points)

        labels = np.asarray(labels)
        max_idx = max(len(scaled_centers) - 1, 0)
        safe_labels = np.clip(labels, 0, max_idx)

        self.shift_trajectories = [
            np.linspace(pt, scaled_centers[safe_labels[i]], self.max_anim_frames)
            for i, pt in enumerate(self.scaled_data)
        ]
        self._log(
            f"הוכנו {len(self.shift_trajectories)} מסלולים עבור {len(scaled_centers)} מרכזים."
        )

    def _animate_mean_shift_frame(self):
        print(f"FRAME {self.anim_frame} START", flush=True)
        if self.anim_frame >= self.max_anim_frames or not self.shift_trajectories:
            self.anim_timer.stop()
            self.current_step = 2
            self.btn_next.setEnabled(True)
            self.btn_next.setText("בצע Inverse Transform לעוגנים")
            n_centers = len(self.anchor_points) if self.anchor_points is not None else 0
            self._log(f"התכנסות הושלמה! אותרו {n_centers} פסגות צפיפות.")
            return

        if self.anim_frame == 0:
            self.ax.clear()
            self.ax.set_facecolor("#1e293b")
            self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")
            self.ax.set_xlabel("Scaled Longitude", color="#94a3b8")
            self.ax.set_ylabel("Scaled Latitude", color="#94a3b8")
            self.ax.tick_params(colors="#94a3b8")

            all_pts = np.vstack(self.shift_trajectories)
            self.ax.set_xlim(all_pts[:, 1].min() - 0.3, all_pts[:, 1].max() + 0.3)
            self.ax.set_ylim(all_pts[:, 0].min() - 0.3, all_pts[:, 0].max() + 0.3)

            self._anim_lines = [
                self.ax.plot([], [], color="#38bdf8", alpha=0.25, linewidth=1)[0]
                for _ in self.shift_trajectories
            ]
            self._anim_scatter = self.ax.scatter([], [], color="#f43f5e", s=40, alpha=0.8)

        curr_pts = np.array([traj[self.anim_frame] for traj in self.shift_trajectories])
        for line, traj in zip(self._anim_lines, self.shift_trajectories):
            line.set_data(traj[: self.anim_frame + 1, 1], traj[: self.anim_frame + 1, 0])

        self._anim_scatter.set_offsets(np.column_stack([curr_pts[:, 1], curr_pts[:, 0]]))
        self.ax.set_title(
            f"3. Mean Shift Convergence: Iteration {self.anim_frame + 1}/{self.max_anim_frames}",
            color="#f8fafc",
            fontsize=13,
            pad=10,
        )
        print(f"FRAME {self.anim_frame} BEFORE DRAW", flush=True)
        self.canvas.draw_idle()
        print(f"FRAME {self.anim_frame} AFTER DRAW", flush=True)
        self.anim_frame += 1

    def _plot_anchor_points(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

        self.ax.scatter(
            self.raw_data[:, 1], self.raw_data[:, 0], color="#64748b", s=30, alpha=0.3, label="Raw Flights"
        )

        self.ax.scatter(
            self.anchor_points[:, 1],
            self.anchor_points[:, 0],
            c=self.anchor_points[:, 7],
            cmap="plasma",
            s=220,
            edgecolors="#ffffff",
            linewidth=2,
            label="Anchor Centers",
        )

        for i, ap in enumerate(self.anchor_points, 1):
            self.ax.annotate(
                f"Anchor #{i}\nΔ={ap[7]:.2f}\nAlt={ap[2]:.0f}m",
                (ap[1], ap[0]),
                textcoords="offset points",
                xytext=(12, 10),
                color="#f8fafc",
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#1e1e2f", ec="#38bdf8", alpha=0.85),
            )

        self.ax.set_title(
            "4. Extracted Anchor Points (Physical World Coordinates)", color="#f8fafc", fontsize=13, pad=10
        )
        self.ax.set_xlabel("Longitude (°E)", color="#94a3b8")
        self.ax.set_ylabel("Latitude (°N)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")
        self.canvas.draw_idle()

        self._log(f"חולצו {len(self.anchor_points)} עוגנים. נתוני ה-Delta סוכמו במדויק לכל אזור.")

    def _plot_kriging_surface(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e293b")

        known_coords = self.anchor_points[:, :3]
        known_deltas = self.anchor_points[:, 7]
        self.kriging.fit(known_coords, known_deltas)

        lon_min, lon_max = self.raw_data[:, 1].min() - 0.05, self.raw_data[:, 1].max() + 0.05
        lat_min, lat_max = self.raw_data[:, 0].min() - 0.05, self.raw_data[:, 0].max() + 0.05
        mean_alt = float(np.mean(self.anchor_points[:, 2]))

        grid_lon, grid_lat = np.meshgrid(
            np.linspace(lon_min, lon_max, 40), np.linspace(lat_min, lat_max, 40)
        )
        grid_delta = np.zeros_like(grid_lon, dtype=float)
        grid_var = np.zeros_like(grid_lon, dtype=float)

        for r in range(grid_lon.shape[0]):
            for c in range(grid_lon.shape[1]):
                target = np.array([grid_lat[r, c], grid_lon[r, c], mean_alt], dtype=float)
                pred_delta, var_val = self.kriging.predict(target)
                grid_delta[r, c] = pred_delta
                grid_var[r, c] = var_val

        self.ax.contourf(grid_lon, grid_lat, grid_delta, levels=50, cmap="viridis", alpha=0.85)
        self.ax.contour(
            grid_lon, grid_lat, grid_delta, levels=10, colors="#ffffff", alpha=0.2, linewidths=0.5
        )
        self.ax.scatter(
            self.anchor_points[:, 1],
            self.anchor_points[:, 0],
            c="#f43f5e",
            s=120,
            edgecolors="#ffffff",
            linewidth=1.5,
            zorder=5,
        )

        self.ax.set_title(
            "5. Continuous Delta Error Surface (Ordinary Kriging Output)",
            color="#f8fafc",
            fontsize=13,
            pad=10,
        )
        self.ax.set_xlabel("Longitude (°E)", color="#94a3b8")
        self.ax.set_ylabel("Latitude (°N)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.canvas.draw_idle()

        self._log(
            f"משטח Kriging הופק בהצלחה! טווח Delta: [{grid_delta.min():.2f}, {grid_delta.max():.2f}], "
            f"שונות ממוצעת: {grid_var.mean():.4f}."
        )

    def _reset(self):
        self.anim_timer.stop()
        self.current_step = 0
        self.btn_next.setEnabled(True)
        self.btn_next.setText("התחל תהליך (Next Step)")
        self.status_lbl.setText("מצב: נתונים גולמיים נטענו")
        self.log_box.clear()
        self._plot_raw_data()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = testMeanshiftKriging()
    window.show()
    sys.exit(app.exec_())