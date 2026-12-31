from dataclasses import dataclass


@dataclass(frozen=True)
class KrigingConfig:
    default_range_a: float = 5.0
    default_sill_c: float = 0.5
    min_variance_floor: float = 1e-4
    nugget: float = 1e-2
    lat_scale: float = 1.0
    lon_scale: float = 1.0
    alt_scale: float = 1000.0


DEFAULT_KRIGING_CONFIG = KrigingConfig()