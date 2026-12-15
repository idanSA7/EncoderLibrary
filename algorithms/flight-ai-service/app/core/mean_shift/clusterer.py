import numpy as np
from sklearn.cluster import MeanShift
from sklearn.preprocessing import StandardScaler
from app.core.mean_shift.config import MeanShiftConfig, DEFAULT_MEAN_SHIFT_CONFIG

class FlightMeanShiftClusterer:
    def __init__(self, config: MeanShiftConfig = DEFAULT_MEAN_SHIFT_CONFIG):
        self.config = config
        self.scaler = StandardScaler()  # <-- השורה שהייתה חסרה
        self.model = MeanShift(bandwidth=self.config.bandwidth, bin_seeding=True)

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
            bandwidth = estimate_bandwidth(scaled_data, n_samples=min(1000, len(scaled_data)))
            if not bandwidth or bandwidth <= 0:
                bandwidth = 1.0

        self.model = MeanShift(bandwidth=bandwidth, bin_seeding=True)
        labels = self.model.fit_predict(scaled_data)
        self.scaled_cluster_centers_ = self.model.cluster_centers_
        self.cluster_centers_ = self.scaler.inverse_transform(self.scaled_cluster_centers_)
        return labels