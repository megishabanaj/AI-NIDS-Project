from pathlib import Path
import pandas as pd

RAW_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\data")

print(f"Looking for CSVs in: {RAW_DIR}")

files = sorted(RAW_DIR.glob("*.csv"))
print(f"Found {len(files)} files. Starting...")

for f in files:
    print(f"\n=== Loading {f.name} ===")
    df = pd.read_csv(f, nrows=5, low_memory=False)
    print(f"Columns ({len(df.columns)}):")
    for c in df.columns:
        print(f"  {repr(c)}")
    print(f"Shape (first 5 rows): {df.shape}")