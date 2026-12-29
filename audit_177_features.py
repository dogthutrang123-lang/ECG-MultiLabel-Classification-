
import pandas as pd
import numpy as np

# Load ECGDeli features
e = pd.read_csv(
    "data/ptbxl_plus/ecgdeli_features.csv"
)

# Identify primary feature columns:
# Exclude _iqr and _count columns
features = [
    c for c in e.columns
    if c != "ecg_id"
    and not c.endswith("_iqr")
    and not c.endswith("_count")
]

print("=== PRIMARY FEATURE AUDIT ===")
print("Total ECG records:", len(e))
print("Total columns:", len(e.columns))
print("Primary features:", len(features))

# Check missing values
missing = e[features].isna().sum()

audit = pd.DataFrame({
    "Feature": features,
    "Missing_count": missing.values,
    "Missing_percent": (
        missing.values / len(e) * 100
    )
})

audit["Non_missing_count"] = (
    len(e) - audit["Missing_count"]
)

print("\n=== MISSING VALUE SUMMARY ===")
print("Features with missing:", (missing > 0).sum())
print("Features without missing:", (missing == 0).sum())
print("Total missing cells:", int(missing.sum()))

print("\n=== TOP 20 FEATURES WITH MOST MISSING ===")
print(
    audit.sort_values(
        "Missing_percent",
        ascending=False
    ).head(20).round(3).to_string(index=False)
)

print("\n=== FEATURES WITH ZERO VARIANCE ===")

constant = [
    c for c in features
    if e[c].nunique(dropna=True) <= 1
]

print("Number of constant features:", len(constant))
print(constant)

# Save audit without changing original data
audit.to_csv(
    "audit_177_features_missing.csv",
    index=False
)

print("\nSaved: audit_177_features_missing.csv")
