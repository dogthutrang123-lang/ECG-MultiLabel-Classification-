
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FEATURE_FILE)

columns = [
    "P_Morph_I",
    "P_Morph_I_count",
    "P_Amp_I",
    "P_Amp_I_count",
    "P_Dur_Global",
    "P_Dur_Global_count",
    "QRS_Dur_Global",
    "QRS_Dur_Global_count",
]

missing_columns = [c for c in columns if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Determine P morphology availability
df["P_Morph_valid"] = df["P_Morph_I"].notna()

count_columns = [
    "P_Morph_I_count",
    "P_Amp_I_count",
    "P_Dur_Global_count",
    "QRS_Dur_Global_count",
]

print("\n=== DATASET SUMMARY ===")
print("Total ECG:", len(df))
print("P_Morph valid:", df["P_Morph_valid"].sum())
print("P_Morph missing:", (~df["P_Morph_valid"]).sum())

# Count availability by P_Morph status
print("\n=== COUNT SUMMARY BY P_MORPH STATUS ===")
summary = df.groupby("P_Morph_valid")[count_columns].agg(
    ["count", "mean", "median", "min", "max"]
)
print(summary.to_string())

# Zero-count proportions by P_Morph status
print("\n=== ZERO COUNT RATE BY P_MORPH STATUS ===")
for col in count_columns:
    print(f"\n{col}")
    print(
        df.groupby("P_Morph_valid")[col]
        .apply(lambda x: (x == 0).mean() * 100)
        .rename("zero_count_percent")
    )

# Compare P morphology count with other P-wave counts
print("\n=== COUNT EQUALITY AUDIT ===")

comparisons = [
    ("P_Morph_I_count", "P_Amp_I_count"),
    ("P_Morph_I_count", "P_Dur_Global_count"),
    ("P_Morph_I_count", "QRS_Dur_Global_count"),
    ("P_Amp_I_count", "P_Dur_Global_count"),
]

results = []

for a, b in comparisons:
    equal = df[a] == df[b]
    result = {
        "feature_A": a,
        "feature_B": b,
        "n_equal": int(equal.sum()),
        "n_total": len(df),
        "equal_percent": equal.mean() * 100,
        "n_A_greater": int((df[a] > df[b]).sum()),
        "n_A_smaller": int((df[a] < df[b]).sum()),
    }
    results.append(result)

    print(f"\n{a} vs {b}")
    print("Equal:", result["n_equal"], "/", result["n_total"])
    print("Equal (%):", round(result["equal_percent"], 3))
    print("A > B:", result["n_A_greater"])
    print("A < B:", result["n_A_smaller"])

comparison_df = pd.DataFrame(results)

# Focus specifically on records with missing P_Morph
missing = df[~df["P_Morph_valid"]].copy()

print("\n=== P_MORPH-MISSING RECORDS ===")
print("Number of records:", len(missing))

for col in count_columns:
    print(
        f"{col}: positive = {(missing[col] > 0).sum()}, "
        f"zero = {(missing[col] == 0).sum()}"
    )

# Save detailed and summary results
summary.to_csv(OUTPUT_DIR / "p_wave_count_summary.csv")
comparison_df.to_csv(
    OUTPUT_DIR / "p_wave_count_comparisons.csv",
    index=False
)

df[columns + ["P_Morph_valid"]].to_csv(
    OUTPUT_DIR / "p_wave_count_detail.csv",
    index=False
)

print("\nSaved results to:", OUTPUT_DIR)
print("=== COMPLETED ===")
