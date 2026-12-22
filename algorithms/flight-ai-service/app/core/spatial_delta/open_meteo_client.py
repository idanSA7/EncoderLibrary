from __future__ import annotations

import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import numpy as np

UPPER_API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MAX_FLIGHT_ALT_M = 12500.0

PRESSURE_LEVELS_M: list[tuple[int, float]] = [
    (1000, 110.0),
    (925, 800.0),
    (850, 1500.0),
    (700, 3000.0),
    (600, 4200.0),
    (500, 5600.0),
    (400, 7200.0),
    (300, 9200.0),
    (250, 10400.0),
    (200, 11800.0),
]


def select_pressure_level(
    alt_m: float, max_alt_m: float = MAX_FLIGHT_ALT_M
) -> int:
    clamped_alt = float(np.clip(alt_m, 0.0, max_alt_m))
    best_hpa, _ = min(
        PRESSURE_LEVELS_M, key=lambda item: abs(item[1] - clamped_alt)
    )
    return best_hpa


def build_upper_hourly_vars() -> str:
    vars_list: list[str] = []
    for hpa, _ in PRESSURE_LEVELS_M:
        vars_list.extend([
            f"temperature_{hpa}hPa",
            f"wind_speed_{hpa}hPa",
            f"wind_direction_{hpa}hPa",
        ])
    return ",".join(vars_list)


UPPER_HOURLY_VARS = build_upper_hourly_vars()


class UpperWeatherCacheStore:
    """אחראי על טעינה, ניקוי ושמירה של קאש Open-Meteo בדיסק."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._data: dict[str, dict] = {}

    @property
    def data(self) -> dict[str, dict]:
        return self._data

    def __len__(self) -> int:
        return len(self._data)

    @staticmethod
    def build_key(lat: float, lon: float, date_str: str) -> str:
        return f"upper_{round(lat, 2)}_{round(lon, 2)}_{date_str}"

    def load(self) -> dict[str, dict]:
        if not self.cache_path.exists():
            self._data = {}
            return self._data

        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            self._data = {}
            return self._data

        cleaned = {
            k: v for k, v in raw.items() if isinstance(v, dict) and len(v) > 0
        }
        removed = len(raw) - len(cleaned)
        if removed > 0:
            print(
                f"Cache cleanup: removed {removed} empty/failed entries.",
                flush=True,
            )
        self._data = cleaned
        return self._data

    def get(self, key: str) -> dict | None:
        cached = self._data.get(key)
        if isinstance(cached, dict) and len(cached) > 0:
            return cached
        return None

    def put(self, key: str, value: dict, persist: bool = True) -> None:
        if not isinstance(value, dict) or len(value) == 0:
            return
        self._data[key] = value
        if persist:
            self.save()

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned = {
            k: v
            for k, v in self._data.items()
            if isinstance(v, dict) and len(v) > 0
        }
        self.cache_path.write_text(json.dumps(cleaned), encoding="utf-8")


class OpenMeteoUpperClient:
    """אחראי על תקשורת HTTP מול Open-Meteo ופיענוח שכבות גובה."""

    def __init__(
        self,
        cache_store: UpperWeatherCacheStore,
        api_url: str = UPPER_API_URL,
        timeout_sec: float = 15.0,
        max_retries: int = 3,
        polite_delay_sec: float = 0.5,
    ) -> None:
        self.cache_store = cache_store
        self.api_url = api_url
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.polite_delay_sec = polite_delay_sec

    def _build_url(self, lat_r: float, lon_r: float, date_str: str) -> str:
        params = urllib.parse.urlencode({
            "latitude": lat_r,
            "longitude": lon_r,
            "start_date": date_str,
            "end_date": date_str,
            "hourly": UPPER_HOURLY_VARS,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        })
        return f"{self.api_url}?{params}"

    def _request_hourly_payload(self, url: str) -> dict:
        with urllib.request.urlopen(url, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hourly = data.get("hourly", {})
        return hourly if isinstance(hourly, dict) else {}

    @staticmethod
    def _parse_hourly_by_level(hourly: dict) -> dict[str, dict[str, dict]]:
        times = hourly.get("time", [])
        by_hour: dict[str, dict[str, dict]] = {}

        for i, t in enumerate(times):
            hour_key = str(t)[:13]
            levels_map: dict[str, dict] = {}
            for hpa, _ in PRESSURE_LEVELS_M:
                temp_arr = hourly.get(f"temperature_{hpa}hPa", [])
                spd_arr = hourly.get(f"wind_speed_{hpa}hPa", [])
                dir_arr = hourly.get(f"wind_direction_{hpa}hPa", [])
                levels_map[str(hpa)] = {
                    "temp_c": temp_arr[i] if i < len(temp_arr) else None,
                    "wind_speed": spd_arr[i] if i < len(spd_arr) else None,
                    "wind_dir": dir_arr[i] if i < len(dir_arr) else None,
                }
            by_hour[hour_key] = levels_map
        return by_hour

    def fetch_hourly(self, lat: float, lon: float, date_str: str) -> dict:
        cache_key = self.cache_store.build_key(lat, lon, date_str)
        cached = self.cache_store.get(cache_key)
        if cached is not None:
            return cached

        url = self._build_url(round(lat, 2), round(lon, 2), date_str)
        for attempt in range(self.max_retries):
            try:
                hourly = self._request_hourly_payload(url)
                by_hour = self._parse_hourly_by_level(hourly)
                if by_hour:
                    self.cache_store.put(cache_key, by_hour, persist=True)
                time.sleep(self.polite_delay_sec)
                return by_hour
            except Exception as exc:
                if attempt == self.max_retries - 1:
                    print(f"API skip ({cache_key}): {exc}", flush=True)
                    return {}
                time.sleep(1.5 * (attempt + 1))
        return {}