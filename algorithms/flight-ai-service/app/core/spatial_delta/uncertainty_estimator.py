from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class UncertaintyConfig:
    """נרמול שונויות Ordinary Kriging לאחוז אי-ודאות עבור CatBoost."""

    ref_var_temp: float = 1.0
    ref_var_u: float = 1.0
    ref_var_v: float = 1.0
    weight_temp: float = 1.0 / 3.0
    weight_u: float = 1.0 / 3.0
    weight_v: float = 1.0 / 3.0
    cap_pct: float = 100.0

    # ממיר את הקונפיגורציה למילון פשוט לשמירה ב-bundle (pickle/JSON)
    def to_dict(self) -> dict[str, float]:
        return {
            "ref_var_temp": self.ref_var_temp,
            "ref_var_u": self.ref_var_u,
            "ref_var_v": self.ref_var_v,
            "weight_temp": self.weight_temp,
            "weight_u": self.weight_u,
            "weight_v": self.weight_v,
            "cap_pct": self.cap_pct,
        }


# ממיר שונויות Kriging לאחוז אי-ודאות חסום (0..cap_pct) בעקומה חלקה ומונוטונית
def variance_to_uncertainty_pct(
    var_temp: float | np.ndarray,
    var_u: float | np.ndarray,
    var_v: float | np.ndarray,
    cfg: UncertaintyConfig,
) -> float | np.ndarray:
    """ממיר שונויות Kriging לאחוז אי-ודאות חסום (0..cap_pct).

    משתמש ב-1 - exp(-ratio) כדי לקבל עקומה חלקה ומונוטונית:
- ratio = 0  -> 0% אי-ודאות (קרוב לעוגן)
- ratio = 1  -> ~63.2%
- ratio >> 1 -> מתקרב ל-cap_pct (רחוק מהעוגנים)
    """
    # מנרמל כל שונות מול שונות הייחוס שלה (עם הגנה מפני חלוקה באפס ושליליות)
    vt = np.maximum(np.asarray(var_temp, dtype=float), 0.0) / max(cfg.ref_var_temp, 1e-9)
    vu = np.maximum(np.asarray(var_u, dtype=float), 0.0) / max(cfg.ref_var_u, 1e-9)
    vv = np.maximum(np.asarray(var_v, dtype=float), 0.0) / max(cfg.ref_var_v, 1e-9)

    # מחשב ממוצע משוקלל של יחסי השונות לפי משקולות המשתמש
    w_sum = max(cfg.weight_temp + cfg.weight_u + cfg.weight_v, 1e-9)
    ratio = (
        cfg.weight_temp * vt
        + cfg.weight_u * vu
        + cfg.weight_v * vv
    ) / w_sum

    # ממפה את היחס לטווח [0, cap_pct] בדעיכה אקספוננציאלית
    pct = cfg.cap_pct * (1.0 - np.exp(-ratio))
    # מחזיר float רגיל עבור סקלרים, ומערך NumPy עבור קלט וקטורי
    if np.ndim(var_temp) == 0 and np.ndim(var_u) == 0 and np.ndim(var_v) == 0:
        return float(pct)
    return pct