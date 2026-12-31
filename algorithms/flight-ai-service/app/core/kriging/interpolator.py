import numpy as np
from app.core.kriging import math as kriging
from app.core.kriging.config import DEFAULT_KRIGING_CONFIG, KrigingConfig


class OrdinaryKriging:
    def __init__(self, config: KrigingConfig = DEFAULT_KRIGING_CONFIG):
        self.config = config

        self._coords: np.ndarray | None = None
        self._deltas: np.ndarray | None = None
        self._sill: float | None = None
        self._kriging_matrix: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._coords is not None and self._kriging_matrix is not None

    def fit(self, known_coords: np.ndarray, known_deltas: np.ndarray) -> None:
        self._coords = np.asarray(known_coords, dtype=float)
        self._deltas = np.asarray(known_deltas, dtype=float)

        self._sill = kriging.calculate_sill(
            self._deltas,
            default_sill=self.config.default_sill_c,
            config=self.config,
        )
        self._kriging_matrix = kriging.build_kriging_matrix(
            self._coords,
            a=self.config.default_range_a,
            c=self._sill,
            config=self.config,
            nugget=self.config.nugget,
        )

    def predict(self, target_coord: np.ndarray) -> tuple[float, float]:
        if not self.is_fitted or self._coords is None or self._deltas is None or self._sill is None:
            raise RuntimeError("Cannot call predict on an unfitted model. Call fit() first.")

        kriging_vector = kriging.build_kriging_vector(
            self._coords,
            np.asarray(target_coord, dtype=float),
            a=self.config.default_range_a,
            c=self._sill,
            config=self.config,
            nugget=self.config.nugget,
        )

        weights = kriging._solve_linear_system(self._kriging_matrix, kriging_vector)

        n_samples = len(self._deltas)
        sample_weights = weights[:n_samples]

        predicted_delta = float(np.sum(sample_weights * self._deltas))
        kriging_variance = float(np.sum(weights * kriging_vector))

        if not np.isfinite(predicted_delta):
            predicted_delta = float(np.mean(self._deltas)) if n_samples > 0 else 0.0
        if not np.isfinite(kriging_variance):
            kriging_variance = float(self._sill)

        return predicted_delta, max(kriging_variance, 0.0)


if __name__ == "__main__":
    coords = np.array([
        [32.0, 34.8, 10.0],
        [32.0, 35.2, 10.0],
        [32.4, 34.8, 10.0],
        [32.4, 35.2, 10.0],
    ])
    deltas = np.array([2.0, 4.0, 2.0, 4.0])

    model = OrdinaryKriging()

    try:
        model.predict(np.array([32.1, 34.9, 10.0]))
        assert False, "Expected RuntimeError when predicting before fit"
    except RuntimeError:
        print("--- Test 1: Unfitted Guard Check ---")
        print("Success: Predict before fit raised RuntimeError as expected.\n")

    model.fit(coords, deltas)

    pred_exact, var_exact = model.predict(coords[0])
    print("--- Test 2: Exact Sample Point ---")
    print(f"Expected: 2.0 | Predicted: {pred_exact:.4f}")
    print(f"Variance: {var_exact:.6f}\n")

    center_coord = np.array([32.2, 35.0, 10.0])
    pred_center, var_center = model.predict(center_coord)
    print("--- Test 3: Center Point ---")
    print(f"Expected: ~3.0 | Predicted: {pred_center:.4f}")
    print(f"Variance: {var_center:.6f}\n")

    assert np.isclose(pred_center, 3.0, atol=0.2), "Center point prediction failed"
    print("All tests passed successfully.")