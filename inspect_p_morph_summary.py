import pandas as pd
import numpy as np

DATA_PATH = "data/ptbxl_plus/ecgdeli_features.csv"

df = pd.read_csv(DATA_PATH)

leads = [
    "I", "II", "III",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "aVF", "aVL", "aVR"
]

print("=== P_MORPH SUMMARY INSPECTION ===")

for lead in leads:
    feature = f"P_Morph_{lead}"
    iqr_col = f"{feature}_iqr"
    count_col = f"{feature}_count"

    print(f"\n--- {feature} ---")

    temp = df[[feature, iqr_col, count_col]].copy()

    valid = temp.dropna(subset=[feature])

    print("Valid records:", len(valid))
    print("Unique primary values:", valid[feature].nunique())

    print("\nPrimary value frequencies:")
    print(valid[feature].value_counts().sort_index())

    print("\nCount statistics:")
    print(valid[count_col].describe())

    print("\nIQR statistics:")
    print(valid[iqr_col].describe())

    print("\nPrimary value vs Count:")
    print(
        valid.groupby(count_col)[feature]
        .agg(["count", "mean", "median", "min", "max"])
        .head(15)
    )

print("\n=== FINISHED ===")