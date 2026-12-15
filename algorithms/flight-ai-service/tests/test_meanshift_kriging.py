import sys
from pathlib import Path

# הוספת תיקיית השורש של השירות ל-sys.path כדי שהייבוא של app יעבוד מכל מקום
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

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
from scipy.interpolate import Rbf

from app.core.mean_shift.clusterer import FlightMeanShiftClusterer
from app.core.mean_shift.config import MeanShiftConfig


class testMeanshiftKriging:
    def __init__(self):
        self.clusterer = FlightMeanShiftClusterer(config=MeanShiftConfig(bandwidth=0.85))

        super().__init__()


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

        self.canvas.draw()
        self._log(f"נטענו {len(self.raw_data)} דגימות טיסה בנות 8 ממדים.")

    def _next_step(self):
        if self.current_step == 0:
            self.scaled_data = self.clusterer.scaler.fit_transform(self.raw_data)
            self.current_step = 1
            self.status_lbl.setText("מצב: Z-score Normalization הושלמה")
            self.btn_next.setText("הרץ אנימציית Mean Shift")
            self._plot_scaled_data()

        elif self.current_step == 1:
            self.btn_next.setEnabled(False)
            self.status_lbl.setText("מצב: Mean Shift מחפש צפיפויות...")
            self._prepare_trajectories()
            self.anim_frame = 0
            self.anim_timer.start(80)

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
        self.ax.set_title("2. Z-Score Space (μ=0, σ=1 Across All 8 Features)", color="#f8fafc", fontsize=13, pad=10)
        self.ax.set_xlabel("Scaled Longitude (Z-Score)", color="#94a3b8")
        self.ax.set_ylabel("Scaled Latitude (Z-Score)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.canvas.draw()
        self._log("נורמליזציה בוצעה: כל 8 הממדים אוזנו ליחידות מידה שוות.")

    def _prepare_trajectories(self):
        self.clusterer.model.fit(self.scaled_data)
        scaled_centers = self.clusterer.model.cluster_centers_
        self.anchor_points = self.clusterer.scaler.inverse_transform(scaled_centers)

        labels = self.clusterer.model.labels_
        self.shift_trajectories = [
            np.linspace(pt, scaled_centers[labels[i]], self.max_anim_frames)
            for i, pt in enumerate(self.scaled_data)
        ]

    def _animate_mean_shift_frame(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

        curr_pts = np.array([traj[self.anim_frame] for traj in self.shift_trajectories])

        for traj in self.shift_trajectories:
            self.ax.plot(
                traj[: self.anim_frame + 1, 1],
                traj[: self.anim_frame + 1, 0],
                color="#38bdf8",
                alpha=0.25,
                linewidth=1,
            )

        self.ax.scatter(curr_pts[:, 1], curr_pts[:, 0], color="#f43f5e", s=40, alpha=0.8)

        bw = self.clusterer.config.bandwidth
        scaled_centers = self.clusterer.model.cluster_centers_
        for center in scaled_centers:
            circle_patch = Circle(
                (center[1], center[0]),
                bw,
                color="#38bdf8",
                fill=False,
                linestyle="--",
                alpha=0.4,
            )
            self.ax.add_patch(circle_patch)

        self.ax.set_title(
            f"3. Mean Shift Convergence: Iteration {self.anim_frame + 1}/{self.max_anim_frames}",
            color="#f8fafc",
            fontsize=13,
            pad=10,
        )
        self.ax.set_xlabel("Scaled Longitude", color="#94a3b8")
        self.ax.set_ylabel("Scaled Latitude", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.canvas.draw()

        self.anim_frame += 1
        if self.anim_frame >= self.max_anim_frames:
            self.anim_timer.stop()
            self.current_step = 2
            self.btn_next.setEnabled(True)
            self.btn_next.setText("בצע Inverse Transform לעוגנים")
            self._log(f"התכנסות הושלמה! אותרו {len(scaled_centers)} פסגות צפיפות.")

    def _plot_anchor_points(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e293b")
        self.ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

        self.ax.scatter(self.raw_data[:, 1], self.raw_data[:, 0], color="#64748b", s=30, alpha=0.3, label="Raw Flights")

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

        self.ax.set_title("4. Extracted Anchor Points (Physical World Coordinates)", color="#f8fafc", fontsize=13, pad=10)
        self.ax.set_xlabel("Longitude (°E)", color="#94a3b8")
        self.ax.set_ylabel("Latitude (°N)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")
        self.canvas.draw()

        self._log(f"חולצו {len(self.anchor_points)} עוגנים. נתוני ה-Delta סוכמו במדויק לכל אזור.")

    def _plot_kriging_surface(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e293b")

        lon_min, lon_max = self.raw_data[:, 1].min() - 0.05, self.raw_data[:, 1].max() + 0.05
        lat_min, lat_max = self.raw_data[:, 0].min() - 0.05, self.raw_data[:, 0].max() + 0.05
        grid_lon, grid_lat = np.meshgrid(np.linspace(lon_min, lon_max, 100), np.linspace(lat_min, lat_max, 100))

        rbf = Rbf(
            self.anchor_points[:, 1],
            self.anchor_points[:, 0],
            self.anchor_points[:, 7],
            function="multiquadric",
            smooth=0.1,
        )
        grid_delta = rbf(grid_lon, grid_lat)

        self.ax.contourf(grid_lon, grid_lat, grid_delta, levels=50, cmap="viridis", alpha=0.85)
        self.ax.contour(grid_lon, grid_lat, grid_delta, levels=10, colors="#ffffff", alpha=0.2, linewidths=0.5)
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
            "5. Continuous Delta Error Surface (Kriging Output for A* Pathfinding)",
            color="#f8fafc",
            fontsize=13,
            pad=10,
        )
        self.ax.set_xlabel("Longitude (°E)", color="#94a3b8")
        self.ax.set_ylabel("Latitude (°N)", color="#94a3b8")
        self.ax.tick_params(colors="#94a3b8")
        self.canvas.draw()

        self._log("משטח השגיאות נפרס במלואו! מוכן להזנה לגריד הניווט של A*.")

    def _reset(self):
        self.current_step = 0
        self.btn_next.setEnabled(True)
        self.btn_next.setText("התחל תהליך (Next Step)")
        self.status_lbl.setText("מצב: נתונים גולמיים נטענו")
        self.log_box.clear()
        self._plot_raw_data()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FlightPipelineVisualizer()
    window.show()
    sys.exit(app.exec_())