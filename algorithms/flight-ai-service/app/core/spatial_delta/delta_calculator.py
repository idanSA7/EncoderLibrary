from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.spatial_delta.open_meteo_client import OpenMeteoUpperClient


class DeltaCalculator:
    """חישוב דלתא בין תצפיות AMDAR לנתוני שכבות גובה מ-Open-Meteo."""

    def __init__(self, client: OpenMeteoUpperClient) -> None:
        self.client = client

    @staticmethod
    def wind_to_uv(
        speed: pd.Series, direction_deg: pd.Series
    ) -> tuple[pd.Series, pd.Series]:
        rad = np.deg2rad(direction_deg)
        return -speed * np.sin(rad), -speed * np.cos(rad)

    def attach_deltas(self, df: pd.DataFrame) -> pd.DataFrame:
        api_temp, api_spd, api_dir = [], [], []
        total = len(df)

        for idx, row in enumerate(df.itertuples(index=False), start=1):
            ts = pd.Timestamp(row.timestamp).tz_convert("UTC")
            hourly = self.client.fetch_hourly(
                float(row.lat), float(row.lon), ts.strftime("%Y-%m-%d")
            )
            pt = hourly.get(ts.strftime("%Y-%m-%dT%H"), {}).get(
                str(int(row.pressure_hpa)), {}
            )
            api_temp.append(pt.get("temp_c", np.nan))
            api_spd.append(pt.get("wind_speed", np.nan))
            api_dir.append(pt.get("wind_dir", np.nan))

            if idx % 25 == 0 or idx == total:
                print(
                    f"Progress: {idx}/{total} | cache size: {len(self.client.cache_store)}",
                    flush=True,
                )

        out = df.copy()
        out["api_temp_c"] = pd.to_numeric(api_temp, errors="coerce")
        out["api_wind_speed"] = pd.to_numeric(api_spd, errors="coerce")
        out["api_wind_dir"] = pd.to_numeric(api_dir, errors="coerce")
        out["api_u_wind"], out["api_v_wind"] = self.wind_to_uv(
            out["api_wind_speed"], out["api_wind_dir"]
        )

        out["delta_temp_c"] = out["temp_c"] - out["api_temp_c"]
        out["delta_u_wind"] = out["u_wind"] - out["api_u_wind"]
        out["delta_v_wind"] = out["v_wind"] - out["api_v_wind"]
        return out.dropna(
            subset=["delta_temp_c", "delta_u_wind", "delta_v_wind"]
        ).reset_index(drop=True)