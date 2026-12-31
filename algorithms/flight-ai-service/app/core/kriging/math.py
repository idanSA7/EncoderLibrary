import numpy as np
from app.core.kriging.config import DEFAULT_KRIGING_CONFIG, KrigingConfig

VARIOGRAM_LINEAR_COEFF = 1.5
VARIOGRAM_CUBIC_COEFF = 0.5
VARIOGRAM_EXPONENT = 3
MIN_SAMPLES_FOR_VARIANCE = 2
LAGRANGE_WEIGHT_CONSTRAINT = 1.0


def scale_coords(
    coords: np.ndarray,
    config: KrigingConfig = DEFAULT_KRIGING_CONFIG,
) -> np.ndarray:
    arr = np.asarray(coords, dtype=float)
    scales = np.array([config.lat_scale, config.lon_scale, config.alt_scale], dtype=float)
    if arr.ndim == 1:
        n = min(len(arr), len(scales))
        scaled = arr.copy()
        scaled[:n] = scaled[:n] / scales[:n]
        return scaled
    n = min(arr.shape[1], len(scales))
    scaled = arr.copy()
    scaled[:, :n] = scaled[:, :n] / scales[:n]
    return scaled


def spherical_variogram(
    h: float,
    a: float = DEFAULT_KRIGING_CONFIG.default_range_a,
    c: float = DEFAULT_KRIGING_CONFIG.default_sill_c,
) -> float:
    if h <= 0.0:
        return 0.0
    if h >= a:
        return c
    ratio = h / a
    return c * (
        VARIOGRAM_LINEAR_COEFF * ratio
        - VARIOGRAM_CUBIC_COEFF * (ratio ** VARIOGRAM_EXPONENT)
    )


def calculate_sill(
    known_deltas: np.ndarray,
    default_sill: float = DEFAULT_KRIGING_CONFIG.default_sill_c,
    config: KrigingConfig = DEFAULT_KRIGING_CONFIG,
) -> float:
    deltas = np.asarray(known_deltas, dtype=float)
    n_samples = len(deltas)
    if n_samples < MIN_SAMPLES_FOR_VARIANCE:
        return default_sill

    mean_delta = float(np.mean(deltas))
    sample_variance = float(np.sum((deltas - mean_delta) ** 2) / (n_samples - 1))
    if not np.isfinite(sample_variance):
        return default_sill

    return max(sample_variance, config.min_variance_floor)


def euclidean_distance(
    known_coords: np.ndarray,
    row_idx: int,
    col_idx: int,
    config: KrigingConfig = DEFAULT_KRIGING_CONFIG,
) -> float:
    scaled = scale_coords(known_coords, config)
    return float(np.linalg.norm(scaled[row_idx] - scaled[col_idx]))


def build_kriging_matrix(
    known_coords: np.ndarray,
    a: float = DEFAULT_KRIGING_CONFIG.default_range_a,
    c: float = DEFAULT_KRIGING_CONFIG.default_sill_c,
    config: KrigingConfig = DEFAULT_KRIGING_CONFIG,
    nugget: float | None = None,
) -> np.ndarray:
    scaled_coords = scale_coords(known_coords, config)
    n_samples = len(scaled_coords)
    eff_nugget = config.nugget if nugget is None else float(nugget)
    kriging_matrix = np.zeros((n_samples + 1, n_samples + 1), dtype=float)

    for row_idx in range(n_samples):
        for col_idx in range(n_samples):
            if row_idx == col_idx:
                kriging_matrix[row_idx, col_idx] = max(eff_nugget * c, 0.0)
            else:
                dist = float(np.linalg.norm(scaled_coords[row_idx] - scaled_coords[col_idx]))
                kriging_matrix[row_idx, col_idx] = spherical_variogram(dist, a, c)

    for idx in range(n_samples):
        kriging_matrix[n_samples, idx] = LAGRANGE_WEIGHT_CONSTRAINT
        kriging_matrix[idx, n_samples] = LAGRANGE_WEIGHT_CONSTRAINT

    return kriging_matrix


def build_kriging_vector(
    known_coords: np.ndarray,
    target_coord: np.ndarray,
    a: float = DEFAULT_KRIGING_CONFIG.default_range_a,
    c: float = DEFAULT_KRIGING_CONFIG.default_sill_c,
    config: KrigingConfig = DEFAULT_KRIGING_CONFIG,
    nugget: float | None = None,
) -> np.ndarray:
    scaled_known = scale_coords(known_coords, config)
    scaled_target = scale_coords(target_coord, config)
    n_samples = len(scaled_known)
    eff_nugget = config.nugget if nugget is None else float(nugget)
    kriging_vector = np.zeros(n_samples + 1, dtype=float)

    for row_idx in range(n_samples):
        dist = float(np.linalg.norm(scaled_known[row_idx] - scaled_target))
        kriging_vector[row_idx] = (
            max(eff_nugget * c, 0.0)
            if dist <= 1e-12
            else spherical_variogram(dist, a, c)
        )

    kriging_vector[n_samples] = LAGRANGE_WEIGHT_CONSTRAINT
    return kriging_vector


def _solve_linear_system(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    try:
        weights = np.linalg.solve(matrix, vector)
        if np.all(np.isfinite(weights)):
            return weights
    except np.linalg.LinAlgError:
        pass
    weights, _, _, _ = np.linalg.lstsq(matrix, vector, rcond=None)
    return weights


def solve_kriging(
    known_coords: np.ndarray,
    known_deltas: np.ndarray,
    target_coord: np.ndarray,
    a: float = DEFAULT_KRIGING_CONFIG.default_range_a,
    c: float | None = None,
    config: KrigingConfig = DEFAULT_KRIGING_CONFIG,
) -> tuple[float, float]:
    deltas = np.asarray(known_deltas, dtype=float)
    if c is None:
        c = calculate_sill(deltas, config.default_sill_c, config)

    kriging_matrix = build_kriging_matrix(known_coords, a, c, config, nugget=config.nugget)
    kriging_vector = build_kriging_vector(known_coords, target_coord, a, c, config, nugget=config.nugget)
    weights = _solve_linear_system(kriging_matrix, kriging_vector)

    n_samples = len(deltas)
    sample_weights = weights[:n_samples]

    predicted_delta = float(np.sum(sample_weights * deltas))
    kriging_variance = float(np.sum(weights * kriging_vector))

    if not np.isfinite(predicted_delta):
        predicted_delta = float(np.mean(deltas)) if n_samples > 0 else 0.0
    if not np.isfinite(kriging_variance):
        kriging_variance = float(c)

    return predicted_delta, max(kriging_variance, 0.0)


if __name__ == "__main__":
    coords = np.array([
        [32.0, 34.8, 10.0],
        [32.0, 35.2, 10.0],
        [32.4, 34.8, 10.0],
        [32.4, 35.2, 10.0],
    ])
    deltas = np.array([2.0, 4.0, 2.0, 4.0])

    pred_exact, var_exact = solve_kriging(coords, deltas, coords[0])
    print("--- Test 1: Exact Sample Point ---")
    print(f"Expected: 2.0 | Predicted: {pred_exact:.4f}")
    print(f"Variance: {var_exact:.6f}\n")

    center_coord = np.array([32.2, 35.0, 10.0])
    pred_center, var_center = solve_kriging(coords, deltas, center_coord)
    print("--- Test 2: Center Point ---")
    print(f"Expected: ~3.0 | Predicted: {pred_center:.4f}")
    print(f"Variance: {var_center:.6f}\n")

    assert np.isclose(pred_center, 3.0, atol=0.2), "Center point prediction failed"
    print("All tests passed successfully.")