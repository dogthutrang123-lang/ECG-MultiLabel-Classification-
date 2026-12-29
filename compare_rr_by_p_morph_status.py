
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FEATURE_FILE)

variables = [
    "RR_Mean_Global",
    "RR_Mean_Global_iqr",
    "RR_Mean_Global_count",
]

required = ["P_Morph_I"] + variables
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["P_Morph_status"] = np.where(
    df["P_Morph_I"].isna(),
    "Missing",
    "Valid"
)

results = []

for variable in variables:
    a = df.loc[
        df["P_Morph_status"] == "Missing", variable
    ].dropna()

    b = df.loc[
        df["P_Morph_status"] == "Valid", variable
    ].dropna()

    test = mannwhitneyu(a, b, alternative="two-sided")

    n1, n2 = len(a), len(b)

    # Rank-biserial correlation
    rbc = 2 * test.statistic / (n1 * n2) - 1

    results.append({
        "variable": variable,
        "n_missing": n1,
        "n_valid": n2,
        "mean_missing": a.mean(),
        "mean_valid": b.mean(),
        "median_missing": a.median(),
        "median_valid": b.median(),
        "sd_missing": a.std(),
        "sd_valid": b.std(),
        "U": test.statistic,
        "p_value": test.pvalue,
        "RBC": rbc,
        "abs_RBC": abs(rbc),
    })

result_df = pd.DataFrame(results)

result_df["q_value"] = multipletests(
    result_df["p_value"],
    method="fdr_bh"
)[1]

print("\n=== RR FEATURES BY P_MORPH STATUS ===")
print(result_df.to_string(index=False))

output_file = OUTPUT_DIR / "rr_features_by_p_morph_status.csv"
result_df.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("=== COMPLETED ===")
