from pathlib import Path
import pandas as pd

dataset_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "nasa_training_data.parquet"
df = pd.read_parquet(dataset_path)

print("Columns:", df.columns.tolist())
print("\nDatetime / time / date columns:", [c for c in df.columns if any(k in c.lower() for k in ("time", "date", "utc", "ts"))])
print("\nHead:\n", df.head(3))