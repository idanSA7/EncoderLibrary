from __future__ import annotations

from pathlib import Path
import pickle
import numpy as np
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = SERVICE_ROOT / "data" / "artifacts"
CSV_PATH = ARTIFACTS_DIR / "amdar_delta_clustered.csv"
MODELS_PATH = ARTIFACTS_DIR / "kriging_models.pkl"

TARGET_COLS = ["delta_temp_c", "delta_u_wind", "delta_v_wind"]


def load_artifacts() -> tuple[pd.DataFrame, object]:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    models = None
    if MODELS_PATH.exists():
        with MODELS_PATH.open("rb") as fh:
            models = pickle.load(fh)
    return df, models


def print_cluster_breakdown(df: pd.DataFrame) -> None:
    if "cluster" not in df.columns:
        print("No 'cluster' column found.")
        return
    counts = df["cluster"].value_counts(dropna=False).sort_index()
    print("=== Cluster Counts ===")
    print(counts.to_string())
    if "is_outlier" in df.columns:
        print("=== Outliers per Cluster ===")
        print(df.groupby("cluster", dropna=False)["is_outlier"].sum().to_string())


def print_metrics(df: pd.DataFrame, label: str) -> None:
    print(f"\n=== Metrics: {label} (rows={len(df)}) ===")
    for col in TARGET_COLS:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        med = float(s.median())
        mae_med = float((s - med).abs().mean())
        print(
            f"{col}: mean={s.mean():.4f} std={s.std():.4f} "
            f"median={med:.4f} MAE_vs_median={mae_med:.4f} "
            f"min={s.min():.4f} max={s.max():.4f}"
        )


def inspect_models_object(models: object) -> None:
    print("\n=== Kriging Models Artifact ===")
    if models is None:
        print("kriging_models.pkl not found.")
        return
    print("Type:", type(models))
    if isinstance(models, dict):
        print("Keys:", list(models.keys()))


def build_clean_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    if "delta_temp_c" in df.columns:
        mask &= df["delta_temp_c"].abs() <= 30.0
    if "delta_u_wind" in df.columns:
        mask &= df["delta_u_wind"].abs() <= 25.0
    if "delta_v_wind" in df.columns:
        mask &= df["delta_v_wind"].abs() <= 25.0
    if "alt" in df.columns and "temp_c" in df.columns:
        mask &= ~((df["alt"] > 8000.0) & (df["temp_c"] > -15.0))
    return mask


def main() -> None:
    df, models = load_artifacts()
    print_cluster_breakdown(df)
    print_metrics(df, "raw_artifacts")
    clean_mask = build_clean_mask(df)
    print_metrics(df.loc[clean_mask], "physically_filtered")
    inspect_models_object(models)


if __name__ == "__main__":
    main()