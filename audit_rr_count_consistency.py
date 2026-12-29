
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

FEATURE_FILE = (
    ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
)

OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FEATURE_FILE)

# ============================================================
# 1. REQUIRED VARIABLES
# ============================================================

columns = [
    "P_Morph_I",
    "P_Morph_I_count",
    "P_Amp_I_count",
    "P_Dur_Global_count",
    "QRS_Dur_Global_count",
    "RR_Mean_Global",
    "RR_Mean_Global_count",
    "RR_Mean_Global_iqr",
]

missing_columns = [c for c in columns if c not in df.columns]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["P_Morph_valid"] = df["P_Morph_I"].notna()

count_columns = [
    "RR_Mean_Global_count",
    "P_Morph_I_count",
    "P_Amp_I_count",
    "P_Dur_Global_count",
    "QRS_Dur_Global_count",
]

# ============================================================
# 2. DATASET SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("1. DATASET SUMMARY")
print("=" * 65)

print("Total ECG:", len(df))
print("P_Morph valid:", df["P_Morph_valid"].sum())
print("P_Morph missing:", (~df["P_Morph_valid"]).sum())

# ============================================================
# 3. COUNT DISTRIBUTION
# ============================================================

print("\n" + "=" * 65)
print("2. COUNT DISTRIBUTION")
print("=" * 65)

summary = df.groupby("P_Morph_valid")[count_columns].agg(
    ["count", "mean", "std", "median", "min", "max"]
)

print(summary.to_string())

summary.to_csv(
    OUTPUT_DIR / "rr_count_distribution_by_p_morph.csv"
)

# ============================================================
# 4. ZERO COUNT RATE
# ============================================================

print("\n" + "=" * 65)
print("3. ZERO COUNT RATE")
print("=" * 65)

zero_results = []

for col in count_columns:

    for status, group in df.groupby("P_Morph_valid"):

        zero_count = int((group[col] == 0).sum())
        total = len(group)

        zero_results.append({
            "P_Morph_valid": status,
            "feature": col,
            "zero_count": zero_count,
            "total": total,
            "zero_percent": zero_count / total * 100
        })

        print(
            f"{col} | P_Morph_valid={status}: "
            f"{zero_count}/{total} "
            f"({zero_count / total * 100:.3f}%)"
        )

pd.DataFrame(zero_results).to_csv(
    OUTPUT_DIR / "rr_count_zero_rates.csv",
    index=False
)

# ============================================================
# 5. CORRELATION BETWEEN COUNT VARIABLES
# ============================================================

print("\n" + "=" * 65)
print("4. COUNT CORRELATIONS")
print("=" * 65)

pearson = df[count_columns].corr(method="pearson")
spearman = df[count_columns].corr(method="spearman")

print("\nPEARSON:")
print(pearson.to_string())

print("\nSPEARMAN:")
print(spearman.to_string())

pearson.to_csv(
    OUTPUT_DIR / "rr_count_pearson_correlation.csv"
)

spearman.to_csv(
    OUTPUT_DIR / "rr_count_spearman_correlation.csv"
)

# Also calculate correlations separately by P_Morph status.
for status, group in df.groupby("P_Morph_valid"):

    subset = group[count_columns]

    subset.corr(method="spearman").to_csv(
        OUTPUT_DIR /
        f"rr_count_spearman_P_Morph_valid_{status}.csv"
    )

# ============================================================
# 6. COUNT EQUALITY AUDIT
# ============================================================

print("\n" + "=" * 65)
print("5. COUNT EQUALITY AUDIT")
print("=" * 65)

comparisons = [
    ("RR_Mean_Global_count", "P_Morph_I_count"),
    ("RR_Mean_Global_count", "P_Amp_I_count"),
    ("RR_Mean_Global_count", "P_Dur_Global_count"),
    ("RR_Mean_Global_count", "QRS_Dur_Global_count"),
    ("P_Morph_I_count", "P_Amp_I_count"),
    ("P_Morph_I_count", "P_Dur_Global_count"),
    ("P_Morph_I_count", "QRS_Dur_Global_count"),
    ("P_Amp_I_count", "P_Dur_Global_count"),
]

equality_results = []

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

    equality_results.append(result)

    print(f"\n{a} vs {b}")
    print("Equal:", result["n_equal"], "/", result["n_total"])
    print("Equal (%):", round(result["equal_percent"], 3))
    print("A > B:", result["n_A_greater"])
    print("A < B:", result["n_A_smaller"])

equality_df = pd.DataFrame(equality_results)

equality_df.to_csv(
    OUTPUT_DIR / "rr_count_equality_audit.csv",
    index=False
)

# ============================================================
# 7. RR MEAN AND RR COUNT RELATIONSHIP
# ============================================================

print("\n" + "=" * 65)
print("6. RR MEAN VS RR COUNT")
print("=" * 65)

rr_summary = df[
    ["RR_Mean_Global", "RR_Mean_Global_count"]
].describe()

print(rr_summary.to_string())

rr_pearson = df[
    ["RR_Mean_Global", "RR_Mean_Global_count"]
].corr(method="pearson").iloc[0, 1]

rr_spearman = df[
    ["RR_Mean_Global", "RR_Mean_Global_count"]
].corr(method="spearman").iloc[0, 1]

print("\nPearson:", rr_pearson)
print("Spearman:", rr_spearman)

# ============================================================
# 8. RR COUNT VS OTHER COUNTS BY P_MORPH STATUS
# ============================================================

print("\n" + "=" * 65)
print("7. RR COUNT COMPARISON BY P_MORPH STATUS")
print("=" * 65)

group_comparison = df.groupby("P_Morph_valid")[
    count_columns
].mean().T

group_comparison.columns = [
    "P_Morph_missing",
    "P_Morph_valid"
]

group_comparison["difference_valid_minus_missing"] = (
    group_comparison["P_Morph_valid"]
    - group_comparison["P_Morph_missing"]
)

print(group_comparison.to_string())

group_comparison.to_csv(
    OUTPUT_DIR / "rr_count_group_mean_comparison.csv"
)

# ============================================================
# 9. SAVE RECORD-LEVEL DATA
# ============================================================

detail_columns = [
    "P_Morph_I",
    "P_Morph_valid",
    "RR_Mean_Global",
    "RR_Mean_Global_count",
    "RR_Mean_Global_iqr",
    "P_Morph_I_count",
    "P_Amp_I_count",
    "P_Dur_Global_count",
    "QRS_Dur_Global_count",
]

df[detail_columns].to_csv(
    OUTPUT_DIR / "rr_count_consistency_detail.csv",
    index=False
)

# ============================================================
# 10. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("ALL ANALYSES COMPLETED")
print("=" * 65)

print("\nSaved files in:")
print(OUTPUT_DIR)
