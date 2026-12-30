
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

leads = [
    "I", "II", "III", "V1", "V2", "V3",
    "V4", "V5", "V6", "aVF", "aVL", "aVR"
]

columns = [f"P_Morph_{lead}" for lead in leads]

df = pd.read_csv(FEATURE_FILE)

missing_columns = [c for c in columns if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Missingness matrix
missing = df[columns].isna()

# Number of missing leads per ECG
df["n_missing_leads"] = missing.sum(axis=1)

print("\n=== DATASET SUMMARY ===")
print("Total ECG:", len(df))
print("Unique ECG IDs:", df["ecg_id"].nunique())

print("\n=== MISSING RATE BY LEAD ===")
lead_summary = pd.DataFrame({
    "lead": leads,
    "valid": [df[c].notna().sum() for c in columns],
    "missing": [df[c].isna().sum() for c in columns],
    "missing_percent": [df[c].isna().mean() * 100 for c in columns]
})
print(lead_summary.to_string(index=False))

print("\n=== NUMBER OF MISSING LEADS PER ECG ===")
print(df["n_missing_leads"].value_counts().sort_index().to_string())

print("\n=== ECG MISSINGNESS PATTERNS ===")
all_missing = (df["n_missing_leads"] == 12).sum()
all_valid = (df["n_missing_leads"] == 0).sum()
partial = ((df["n_missing_leads"] > 0) &
           (df["n_missing_leads"] < 12)).sum()

print("Missing all 12 leads:", all_missing)
print("Valid all 12 leads:", all_valid)
print("Partially missing:", partial)

# Check whether all leads have identical missingness
reference = missing[columns[0]]
identical = all(
    missing[c].equals(reference)
    for c in columns[1:]
)
print("\nAll 12 leads have identical missingness:", identical)

# Save results
lead_summary.to_csv(
    OUTPUT_DIR / "p_morph_missingness_by_lead.csv",
    index=False
)

pattern_output = df[
    ["ecg_id", "n_missing_leads"] + columns
].copy()

pattern_output.to_csv(
    OUTPUT_DIR / "p_morph_missingness_12leads_detail.csv",
    index=False
)

print("\nSaved results to:", OUTPUT_DIR)
print("=== COMPLETED ===")
