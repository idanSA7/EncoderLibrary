import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.preprocessing import StandardScaler

from app.core.mean_shift.config import DEFAULT_MEAN_SHIFT_CONFIG, MeanShiftConfig


class FlightMeanShiftClusterer:
    def __init__(self, config: MeanShiftConfig = DEFAULT_MEAN_SHIFT_CONFIG):
        self.config = config
        self.scaler = StandardScaler()
        self.bandwidth_: float | None = None
        initial_bw = 1.0 if self.config.bandwidth is None else self.config.bandwidth
        self.model = MeanShift(
            bandwidth=initial_bw,
            max_iter=self.config.max_iterations,
            bin_seeding=self.config.bin_seeding,
        )

    def _prepare_input(self, data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.size > 0 and not np.isfinite(arr).all():
            raise ValueError("FlightMeanShiftClusterer received non-finite values in input data.")
        return arr

    def _resolve_weights(self, n_cols: int) -> np.ndarray:
        weights = self.config.feature_weights
        if not weights:
            return np.ones(n_cols, dtype=np.float64)
        if len(weights) != n_cols:
            raise ValueError(
                f"feature_weights length ({len(weights)}) does not match input columns ({n_cols})."
            )
        return np.asarray(weights, dtype=np.float64)

    def _apply_weights(self, scaled_data: np.ndarray) -> np.ndarray:
        w = self._resolve_weights(scaled_data.shape[1])
        return scaled_data * w

    def _estimate_bw(self, weighted_data: np.ndarray) -> float:
        if len(weighted_data) < 2:
            return 1.0
        bw = estimate_bandwidth(
            weighted_data,
            quantile=self.config.quantile,
            n_samples=min(self.config.estimate_samples, len(weighted_data)),
        )
        if not bw or not np.isfinite(bw) or bw <= 0:
            return 1.0
        return float(bw)

    def fit_predict(self, data: np.ndarray) -> np.ndarray:
        """Fits MeanShift on weighted scaled features and returns cluster label per input row."""
        arr = self._prepare_input(data)
        if arr.shape[0] == 0:
            n_cols = arr.shape[1] if arr.ndim == 2 else 0
            self.last_scaled_data = np.empty((0, n_cols), dtype=np.float64)
            self.scaled_cluster_centers_ = np.empty((0, n_cols), dtype=np.float64)
            self.cluster_centers_ = np.empty((0, n_cols), dtype=np.float64)
            self.bandwidth_ = None
            return np.array([], dtype=int)

        w = self._resolve_weights(arr.shape[1])
        scaled_data = self.scaler.fit_transform(arr)
        weighted_data = scaled_data * w
        self.last_scaled_data = weighted_data

        bandwidth = (
            self.config.bandwidth
            if self.config.bandwidth is not None
            else self._estimate_bw(weighted_data)
        )

        best_labels: np.ndarray | None = None
        best_model: MeanShift | None = None
        best_bw = bandwidth
        best_count = -1

        attempts = 1 if self.config.bandwidth is not None else max(1, self.config.fallback_attempts)
        current_bw = bandwidth

        for _ in range(attempts):
            model = MeanShift(
                bandwidth=current_bw,
                max_iter=self.config.max_iterations,
                bin_seeding=self.config.bin_seeding,
            )
            labels = model.fit_predict(weighted_data)
            n_clusters = int(len(np.unique(labels)))

            if n_clusters > best_count:
                best_count = n_clusters
                best_labels = labels
                best_model = model
                best_bw = current_bw

            if n_clusters >= self.config.min_clusters:
                break

            current_bw = max(current_bw * self.config.fallback_bandwidth_scale, 1e-3)

        assert best_model is not None and best_labels is not None
        self.model = best_model
        self.bandwidth_ = best_bw
        self.scaled_cluster_centers_ = best_model.cluster_centers_

        unweighted_centers = self.scaled_cluster_centers_ / w
        self.cluster_centers_ = self.scaler.inverse_transform(unweighted_centers)
        return best_labels