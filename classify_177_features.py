
import pandas as pd

e = pd.read_csv(
    "data/ptbxl_plus/ecgdeli_features.csv"
)

features = [
    c for c in e.columns
    if c != "ecg_id"
    and not c.endswith("_iqr")
    and not c.endswith("_count")
]

# P_Morph is explicitly categorical
categorical = [
    c for c in features
    if c.startswith("P_Morph_")
]

continuous_candidates = [
    c for c in features
    if c not in categorical
]

print("=== FEATURE CLASSIFICATION ===")
print("Total primary features:", len(features))
print("Categorical features:", len(categorical))
print("Continuous candidates:", len(continuous_candidates))

print("\n=== CATEGORICAL FEATURES ===")
print(categorical)

print("\n=== CONTINUOUS CANDIDATES ===")
print(continuous_candidates)

print("\n=== DATA TYPE CHECK ===")
print(
    e[features].dtypes.value_counts().to_string()
)

print("\n=== UNIQUE VALUES OF P_MORPH ===")

for col in categorical:
    print(
        col,
        sorted(e[col].dropna().unique().tolist())
    )
