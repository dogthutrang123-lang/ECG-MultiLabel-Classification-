
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
META_FILE = ROOT / "data" / "ptbxl_database.csv"
OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
features = pd.read_csv(FEATURE_FILE)
metadata = pd.read_csv(META_FILE)

# Merge diagnostic metadata
df = features.merge(
    metadata[["ecg_id", "patient_id"]],
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

# Define columns
p_count = "P_Morph_I_count"
p_morph = "P_Morph_I"
qrs_count = "QRS_Dur_Global_count"

required = [p_count, p_morph, qrs_count]
missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Basic audit
df["P_Morph_valid"] = df[p_morph].notna()
df["P_Count_positive"] = df[p_count] > 0
df["QRS_Count_positive"] = df[qrs_count] > 0

print("\n=== BASIC AUDIT ===")
print("Total ECG:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("P_Morph valid:", df["P_Morph_valid"].sum())
print("P_Morph missing:", (~df["P_Morph_valid"]).sum())

print("\n=== COUNT CONSISTENCY ===")
print(pd.crosstab(
    df["P_Morph_valid"],
    df["P_Count_positive"],
    rownames=["P_Morph valid"],
    colnames=["P_Morph count > 0"]
))

print("\n=== QRS COUNT SUMMARY ===")
print(df[qrs_count].describe())

print("\n=== P COUNT SUMMARY ===")
print(df[p_count].describe())

# Compare QRS count and P morphology count
valid = df[
    df[p_count].notna()
    & df[qrs_count].notna()
].copy()

valid["count_difference"] = (
    valid[qrs_count] - valid[p_count]
)

valid["count_ratio"] = np.where(
    valid[qrs_count] > 0,
    valid[p_count] / valid[qrs_count],
    np.nan
)

print("\n=== ALL RECORDS: QRS vs P COUNT ===")
print("N:", len(valid))
print("Exact equality:", (valid[qrs_count] == valid[p_count]).sum())
print("P count > QRS count:", (valid[p_count] > valid[qrs_count]).sum())
print("P count < QRS count:", (valid[p_count] < valid[qrs_count]).sum())

print("\nCount difference summary:")
print(valid["count_difference"].describe())

print("\nCount ratio summary:")
print(valid["count_ratio"].describe())

rho, p_value = spearmanr(valid[qrs_count], valid[p_count])
print("\nSpearman correlation:")
print("rho:", rho)
print("p-value:", p_value)

# Compare valid and missing P_Morph groups
print("\n=== QRS COUNT BY P_MORPH AVAILABILITY ===")
print(
    df.groupby("P_Morph_valid")[qrs_count]
    .agg(["count", "mean", "std", "median", "min", "max"])
)

# Detailed output
output_file = OUTPUT_DIR / "p_morph_vs_qrs_count.csv"
valid.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("=== COMPLETED ===")

