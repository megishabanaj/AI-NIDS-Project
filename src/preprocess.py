from pathlib import Path
import pandas as pd
import numpy as np

# Paths
RAW_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\data")
OUT_FILE = Path(r"C:\Users\User\Desktop\AI in NIDS\project\data\cleaned_cicids2017.csv")

# Find all CSVs
files = sorted(RAW_DIR.glob("*.csv"))
dfs = []

print(f"Found {len(files)} files. Starting preprocessing...\n")

for f in files:
    print(f"Loading {f.name}...")
    
    # 1. Read the file (utf-8-sig fixes the weird 'ï»¿' character)
    df = pd.read_csv(f, encoding='utf-8-sig', low_memory=False)
    
    # 2. Clean column names (remove leading/trailing spaces)
    df.columns = df.columns.str.strip()
    
    # 3. Replace infinity values with NaN, then drop all NaNs
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # 4. Drop duplicate rows (optional, but good for training)
    df.drop_duplicates(inplace=True)
    
    dfs.append(df)
    print(f"  -> Kept {df.shape[0]} rows.")

print("\nMerging all days together...")
merged_df = pd.concat(dfs, ignore_index=True)
print(f"Total dataset shape: {merged_df.shape}")

# Save the cleaned data
print(f"\nSaving to {OUT_FILE}...")
merged_df.to_csv(OUT_FILE, index=False)
print("Done! Preprocessing complete.")