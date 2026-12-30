import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.preprocessing import StandardScaler

from app.core.mean_shift.config import DEFAULT_MEAN_SHIFT_CONFIG, MeanShiftConfig


class FlightMeanShiftClusterer:
    def __init__(self, config: MeanShiftConfig = DEFAULT_MEAN_SHIFT_CONFIG):
        self.config = config
        self.scaler = StandardScaler()
        initial_bw = 1.0 if self.config.bandwidth is None else self.config.bandwidth
        self.model = MeanShift(
            bandwidth=initial_bw,
            max_iter=self.config.max_iterations,
            bin_seeding=True,
        )

    def _prepare_input(self, data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr

    def fit_predict(self, data: np.ndarray) -> np.ndarray:
        """Fits MeanShift on scaled features and returns cluster label per input row."""
        arr = self._prepare_input(data)
        if arr.shape[0] == 0:
            n_cols = arr.shape[1] if arr.ndim == 2 else 0
            self.last_scaled_data = np.empty((0, n_cols), dtype=np.float64)
            self.scaled_cluster_centers_ = np.empty((0, n_cols), dtype=np.float64)
            self.cluster_centers_ = np.empty((0, n_cols), dtype=np.float64)
            return np.array([], dtype=int)

        scaled_data = self.scaler.fit_transform(arr)
        self.last_scaled_data = scaled_data

        bandwidth = self.config.bandwidth
        if bandwidth is None:
            if len(scaled_data) >= 2:
                bandwidth = estimate_bandwidth(
                    scaled_data,
                    quantile=0.25,
                    n_samples=min(1000, len(scaled_data)),
                )
            if not bandwidth or bandwidth <= 0:
                bandwidth = 1.5

        self.model = MeanShift(
            bandwidth=bandwidth,
            max_iter=self.config.max_iterations,
            bin_seeding=True,
        )
        labels = self.model.fit_predict(scaled_data)
        self.scaled_cluster_centers_ = self.model.cluster_centers_
        self.cluster_centers_ = self.scaler.inverse_transform(self.scaled_cluster_centers_)
        return labels