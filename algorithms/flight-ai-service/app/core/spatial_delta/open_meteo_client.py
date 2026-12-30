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
    (1000, 110.0), (925, 800.0), (850, 1500.0), (700, 3000.0), (600, 4200.0),
    (500, 5600.0), (400, 7200.0), (300, 9200.0), (250, 10400.0), (200, 11800.0),
]


# בוחר את שכבת הלחץ (hPa) הקרובה ביותר לגובה הטיסה המוגבל
def select_pressure_level(alt_m: float, max_alt_m: float = MAX_FLIGHT_ALT_M) -> int:
    clamped = float(np.clip(alt_m, 0.0, max_alt_m))
    best_hpa, _ = min(PRESSURE_LEVELS_M, key=lambda item: abs(item[1] - clamped))
    return best_hpa


# בונה מחרוזת מופרדת בפסיקים של כל משתני הגובה (טמפרטורה ורוח) לכל שכבות הלחץ
def build_upper_hourly_vars() -> str:
    vars_list = [
        var
        for hpa, _ in PRESSURE_LEVELS_M
        for var in (
            f"temperature_{hpa}hPa",
            f"wind_speed_{hpa}hPa",
            f"wind_direction_{hpa}hPa",
        )
    ]
    return ",".join(vars_list)


UPPER_HOURLY_VARS = build_upper_hourly_vars()


class UpperWeatherCacheStore:
    """טעינה, ניקוי ושמירה של קאש Open-Meteo בדיסק."""

    # מאתחל את מנהל הקאש עם נתיב הקובץ ומילון פנימי ריק
    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._data: dict[str, dict] = {}

    # מחזיר את מספר הרשומות השמורות בזיכרון הקאש
    def __len__(self) -> int:
        return len(self._data)

    # מייצר מפתח קאש אחיד לפי קואורדינטות מעוגלות ותאריך
    @staticmethod
    def build_key(lat: float, lon: float, date_str: str) -> str:
        return f"upper_{round(lat, 2)}_{round(lon, 2)}_{date_str}"

    # מסנן ערכים פגומים או ריקים כך שיישארו רק מילונים לא ריקים
    @staticmethod
    def _clean(raw: object) -> dict[str, dict]:
        if not isinstance(raw, dict):
            return {}
        return {k: v for k, v in raw.items() if isinstance(v, dict) and v}

    # טוען את הקאש מהדיסק, מנקה רשומות פגומות ומדווח אם הוסרו ערכים
    def load(self) -> dict[str, dict]:
        if not self.cache_path.exists():
            self._data = {}
            return self._data
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self._data = self._clean(raw)
        removed = len(raw) - len(self._data) if isinstance(raw, dict) else 0
        if removed > 0:
            print(f"Cache cleanup: removed {removed} empty/failed entries.", flush=True)
        return self._data

    # שולף רשומה מהקאש רק אם היא מילון תקין ולא ריק
    def get(self, key: str) -> dict | None:
        val = self._data.get(key)
        return val if isinstance(val, dict) and val else None

    # שומר רשומה חדשה בזיכרון ובאופציה גם כותב מיד לדיסק
    def put(self, key: str, value: dict, persist: bool = True) -> None:
        if not isinstance(value, dict) or not value:
            return
        self._data[key] = value
        if persist:
            self.save()

    # מנקה את הנתונים ושומר את הקאש כ-JSON לדיסק
    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._data = self._clean(self._data)
        self.cache_path.write_text(json.dumps(self._data), encoding="utf-8")


class OpenMeteoUpperClient:
    """שליפת שכבות גובה מ-Open-Meteo עם ניסיונות חוזרים וקאש."""

    # מאתחל את הלקוח עם קאש, כתובת API והגדרות timeout, retries והשהיה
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

    # מרכיב את כתובת ה-URL המלאה עם פרמטרי השאילתה ל-Open-Meteo
    def _build_url(self, lat_r: float, lon_r: float, date_str: str) -> str:
        params = urllib.parse.urlencode({
            "latitude": lat_r, "longitude": lon_r,
            "start_date": date_str, "end_date": date_str,
            "hourly": UPPER_HOURLY_VARS, "wind_speed_unit": "ms", "timezone": "UTC",
        })
        return f"{self.api_url}?{params}"

    # מארגן את התשובה השעתית של ה-API למבנה מקונן: [שעה][hPa] -> נתוני טמפרטורה ורוח
    @staticmethod
    def _parse_hourly(hourly: dict) -> dict[str, dict[str, dict]]:
        times = hourly.get("time", [])
        by_hour: dict[str, dict[str, dict]] = {}
        for i, t in enumerate(times):
            levels_map: dict[str, dict] = {}
            for hpa, _ in PRESSURE_LEVELS_M:
                t_arr = hourly.get(f"temperature_{hpa}hPa", [])
                s_arr = hourly.get(f"wind_speed_{hpa}hPa", [])
                d_arr = hourly.get(f"wind_direction_{hpa}hPa", [])
                levels_map[str(hpa)] = {
                    "temp_c": t_arr[i] if i < len(t_arr) else None,
                    "wind_speed": s_arr[i] if i < len(s_arr) else None,
                    "wind_dir": d_arr[i] if i < len(d_arr) else None,
                }
            # חותכים ל-13 תווים (YYYY-MM-DDTHH) כדי להתאים למפתח השעה ב-DeltaCalculator
            by_hour[str(t)[:13]] = levels_map
        return by_hour

    # שולף נתוני שכבות גובה מהקאש או מ-Open-Meteo עם backoff בין ניסיונות חוזרים
    def fetch_hourly(self, lat: float, lon: float, date_str: str) -> dict:
        key = self.cache_store.build_key(lat, lon, date_str)
        if (cached := self.cache_store.get(key)) is not None:
            return cached

        url = self._build_url(round(lat, 2), round(lon, 2), date_str)
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout_sec) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                hourly = payload.get("hourly", {})
                by_hour = self._parse_hourly(hourly if isinstance(hourly, dict) else {})
                if by_hour:
                    self.cache_store.put(key, by_hour, persist=True)
                # השהיה קצרה כדי לא להעמיס על ה-API בין בקשות
                time.sleep(self.polite_delay_sec)
                return by_hour
            except Exception as exc:
                if attempt == self.max_retries - 1:
                    print(f"API skip ({key}): {exc}", flush=True)
                    return {}
                # המתנה מדורגת לפני ניסיון חוזר
                time.sleep(1.5 * (attempt + 1))
        return {}