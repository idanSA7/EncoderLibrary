from __future__ import annotations

from pathlib import Path
import sys

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.core.spatial_delta import PipelineConfig, SpatialDeltaPipeline

DATA_DIR = SERVICE_ROOT / "data"


def main() -> None:
    config = PipelineConfig(
        amdar_csv=DATA_DIR / "raw" / "ukmo-metdb_amdars_20260104.csv",
        cache_path=DATA_DIR / "cache" / "weather_api_upper_cache.json",
        out_csv=DATA_DIR / "artifacts" / "amdar_delta_conus.csv",
        models_path=DATA_DIR / "artifacts" / "kriging_models_conus.pkl",
        nrows=2000,
        region_filter="conus",
    )
    SpatialDeltaPipeline(config).run()


if __name__ == "__main__":
    main()