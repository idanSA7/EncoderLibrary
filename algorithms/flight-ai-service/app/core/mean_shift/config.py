from dataclasses import dataclass


@dataclass(frozen=True)
class MeanShiftConfig:
    bandwidth: float | None = None
    quantile: float = 0.12
    estimate_samples: int = 1000
    epsilon: float = 1e-3
    max_iterations: int = 300
    bin_seeding: bool = True
    cluster_merge_threshold: float = 0.5
    min_clusters: int = 8
    fallback_bandwidth_scale: float = 0.65
    fallback_attempts: int = 3
    # סדר העמודות תואם ל-SpatialDeltaPipeline.FEATURE_COLS:
    # [lat, lon, alt_clamped, temp_c, u_wind, v_wind, delta_temp_c, delta_u_wind, delta_v_wind]
    feature_weights: tuple[float, ...] = (
        1.8, 1.8, 1.5,
        0.5, 0.5, 0.5,
        0.7, 0.7, 0.7,
    )


DEFAULT_MEAN_SHIFT_CONFIG = MeanShiftConfig()