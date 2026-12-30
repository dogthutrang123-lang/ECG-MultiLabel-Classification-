
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"

OUT = ROOT / "results" / "p_morph_missingness"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FILE)

rr = "RR_Mean_Global_count"
pamp = "P_Amp_I_count"

df["count_difference"] = df[pamp] - df[rr]

print("\n=== COUNT OFFSET VERIFICATION ===")
print("Total ECG:", len(df))

print("\nDifference distribution:")
print(df["count_difference"].value_counts(dropna=False).sort_index())

print("\nDescriptive statistics:")
print(df["count_difference"].describe())

print("\nAll differences equal to 1:")
print((df["count_difference"] == 1).all())

print("\nNumber not equal to 1:")
print((df["count_difference"] != 1).sum())

print("\n=== CHECK BY P_MORPH STATUS ===")

df["P_Morph_valid"] = df["P_Morph_I"].notna()

print(
    df.groupby("P_Morph_valid")["count_difference"]
    .agg(["count", "mean", "std", "min", "max"])
)

print("\n=== SAMPLE RECORDS ===")

print(
    df[
        [
            "P_Morph_I",
            rr,
            pamp,
            "count_difference"
        ]
    ].head(20).to_string(index=False)
)

output_file = OUT / "rr_count_offset_verification.csv"

df[
    [
        "P_Morph_I",
        rr,
        pamp,
        "count_difference"
    ]
].to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("=== COMPLETED ===")
