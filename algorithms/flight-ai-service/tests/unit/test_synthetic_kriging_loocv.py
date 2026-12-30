import numpy as np
from app.core.kriging.interpolator import OrdinaryKriging
from app.core.mean_shift.clusterer import FlightMeanShiftClusterer

# מדפיס בתחילת הבדיקה את מטרת הטסט (קלאסטרינג ו-LOOCV סינתטי ל-Ordinary Kriging)
print(
    "[TEST] Kriging + Mean Shift synthetic check: verifies FlightMeanShiftClusterer "
    "and computes Leave-One-Out CV MAE on a known smooth delta_temp field.",
    flush=True,
)

# יוצר מחולל מספרים אקראיים קבוע לשחזוריות ודוגם 120 נקודות תלת-ממדיות במרחב
rng = np.random.default_rng(42)
n = 120
lat = rng.uniform(30.0, 35.0, n)
lon = rng.uniform(34.0, 38.0, n)
alt = rng.uniform(1000.0, 10000.0, n)

# שדה דלתא חלק וידוע מראש
delta_temp = 0.4 * (lat - 32.0) - 0.2 * (lon - 36.0) + 0.0002 * alt
delta_u = np.zeros(n)
delta_v = np.zeros(n)

# מרכיב מטריצת פיצ'רים בפורמט ש-FlightMeanShiftClusterer מצפה לו
X = np.column_stack([
    lat, lon, alt,
    np.zeros(n), np.zeros(n), np.zeros(n),
    delta_temp, delta_u, delta_v,
])

# מריץ Mean Shift כדי לוודא שהקלאסטרינג עובד על הקלט הסינתטי
clusterer = FlightMeanShiftClusterer()
labels = clusterer.fit_predict(X)
coords = np.column_stack([lat, lon, alt])

# LOOCV פשוט על מדגם סינתטי חלק: מאמן בכל איטרציה על n-1 נקודות ובודק על הנקודה שהושמטה
errs = []
for i in range(n):
    mask = np.arange(n) != i
    kr = OrdinaryKriging()
    kr.fit(coords[mask], delta_temp[mask])
    pred, _ = kr.predict(coords[i])
    errs.append(abs(pred - delta_temp[i]))

# מדפיס מספר אשכולות שזוהו ושגיאה מוחלטת ממוצעת (MAE) של האינטרפולציה
print("Clusters:", len(np.unique(labels)), "| Synthetic LOOCV MAE:", float(np.mean(errs)))