from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from app.core.kriging.interpolator import OrdinaryKriging

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "amdar_delta_clustered.csv"
MIN_CLUSTER_SIZE = 2


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    df_clean = df.loc[~df["is_outlier"].astype(bool)].copy() if "is_outlier" in df.columns else df.copy()

    counts = df_clean["cluster"].value_counts()
    valid_clusters = counts[counts >= MIN_CLUSTER_SIZE].index
    src = df_clean[df_clean["cluster"].isin(valid_clusters)].copy()

    cols = ["lat", "lon", "alt_clamped", "delta_temp_c", "delta_u_wind", "delta_v_wind"]
    anchors = src.groupby("cluster", as_index=False)[cols].mean().sort_values("cluster").reset_index(drop=True)
    coords = anchors[["lat", "lon", "alt_clamped"]].to_numpy(dtype=float)

    print("Anchors summary:")
    print(anchors[["cluster", "lat", "lon", "alt_clamped", "delta_temp_c", "delta_u_wind", "delta_v_wind"]].to_string(index=False))

    # מטריצת מרחק גיאוגרפי גס (מעלות) בין עוגנים
    d_lat = coords[:, 0:1] - coords[:, 0:1].T
    d_lon = coords[:, 1:2] - coords[:, 1:2].T
    deg_dist = np.sqrt(d_lat**2 + d_lon**2)
    print("\nPairwise approx lat/lon distance (deg):")
    print(np.round(deg_dist, 2))

    # פירוט LOOCV לפי עוגן עבור delta_v_wind
    vals_v = anchors["delta_v_wind"].to_numpy(dtype=float)
    n = len(vals_v)
    rows = []
    for i in range(n):
        mask = np.arange(n) != i
        model = OrdinaryKriging()
        model.fit(coords[mask], vals_v[mask])
        pred, var = model.predict(coords[i])
        err = float(pred) - float(vals_v[i])
        rows.append({
            "cluster": int(anchors.loc[i, "cluster"]),
            "n_rows": int(counts.loc[anchors.loc[i, "cluster"]]),
            "true_v": float(vals_v[i]),
            "pred_v": float(pred),
            "abs_err": abs(err),
            "var": float(var),
        })

    res = pd.DataFrame(rows).sort_values("abs_err", ascending=False)
    print("\nLOOCV breakdown for delta_v_wind (sorted by abs_err):")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()