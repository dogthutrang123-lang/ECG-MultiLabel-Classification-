
from pathlib import Path
import ast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kruskal


ROOT = Path(__file__).resolve().parent

FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
META_FILE = ROOT / "data" / "ptbxl_database.csv"
SCP_FILE = ROOT / "data" / "scp_statements.csv"

OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

COUNT_COL = "P_Morph_I_count"
MORPH_COL = "P_Morph_I"
RR_COL = "RR_Mean_Global"


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading datasets...")

features = pd.read_csv(FEATURE_FILE)
metadata = pd.read_csv(META_FILE)
scp = pd.read_csv(SCP_FILE)

scp = scp.rename(columns={"Unnamed: 0": "scp_code"})

required_features = [COUNT_COL, MORPH_COL, RR_COL]

for col in required_features:
    if col not in features.columns:
        raise ValueError(f"Missing feature column: {col}")


# ============================================================
# 2. BUILD DIAGNOSTIC LABELS
# ============================================================

scp["diagnostic"] = scp["diagnostic"].fillna(0).astype(int)

diagnostic_map = (
    scp.loc[
        scp["diagnostic"] == 1,
        ["scp_code", "diagnostic_class"]
    ]
    .drop_duplicates("scp_code")
)

code_to_class = dict(
    zip(
        diagnostic_map["scp_code"],
        diagnostic_map["diagnostic_class"]
    )
)


def get_target_labels(code_string):
    try:
        codes = ast.literal_eval(code_string)
    except (ValueError, SyntaxError, TypeError):
        codes = {}

    result = {label: 0 for label in LABELS}

    if isinstance(codes, dict):
        for code in codes:
            label = code_to_class.get(code)

            if label in result:
                result[label] = 1

    return result


label_df = pd.DataFrame(
    metadata["scp_codes"].apply(get_target_labels).tolist(),
    index=metadata.index
)

metadata = pd.concat([metadata, label_df], axis=1)

metadata = metadata.loc[
    metadata[LABELS].sum(axis=1) > 0
].copy()


# ============================================================
# 3. MERGE DATA
# ============================================================

data = metadata.merge(
    features[["ecg_id", COUNT_COL, MORPH_COL, RR_COL]],
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("\nDATA OVERVIEW")
print("Target ECG records:", len(data))
print("Unique patients:", data["patient_id"].nunique())


# ============================================================
# 4. BASIC COUNT AUDIT
# ============================================================

print("\nCOUNT AUDIT")

print("Count missing:", data[COUNT_COL].isna().sum())
print("Count equal zero:", (data[COUNT_COL] == 0).sum())
print("Count greater than zero:", (data[COUNT_COL] > 0).sum())

print(
    "P_Morph missing:",
    data[MORPH_COL].isna().sum()
)

print(
    "P_Morph valid:",
    data[MORPH_COL].notna().sum()
)

print(
    "Count zero but P_Morph valid:",
    (
        (data[COUNT_COL] == 0)
        & data[MORPH_COL].notna()
    ).sum()
)

print(
    "Count positive but P_Morph missing:",
    (
        (data[COUNT_COL] > 0)
        & data[MORPH_COL].isna()
    ).sum()
)


# ============================================================
# 5. CREATE RR QUARTILES
# ============================================================

data["RR_quartile"] = pd.qcut(
    data[RR_COL],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)


# ============================================================
# 6. DESCRIPTIVE COUNT BY RR QUARTILE
# ============================================================

def summarize_count(group):
    values = group[COUNT_COL].dropna()

    return pd.Series({
        "n_records": len(group),
        "n_count_positive": (group[COUNT_COL] > 0).sum(),
        "n_count_zero": (group[COUNT_COL] == 0).sum(),
        "valid_count_rate_pct": (
            (group[COUNT_COL] > 0).mean() * 100
        ),
        "count_mean": values.mean(),
        "count_sd": values.std(),
        "count_median": values.median(),
        "count_q1": values.quantile(0.25),
        "count_q3": values.quantile(0.75),
        "count_min": values.min(),
        "count_max": values.max()
    })


all_summary = (
    data.groupby("RR_quartile", observed=False)
    .apply(summarize_count, include_groups=False)
    .reset_index()
)

print("\n=== COUNT BY RR QUARTILE: ALL RECORDS ===")
print(all_summary.round(4).to_string(index=False))


# ============================================================
# 7. COUNT ANALYSIS AMONG VALID P_MORPH ONLY
# ============================================================

valid_data = data.loc[
    data[MORPH_COL].notna()
    & (data[COUNT_COL] > 0)
].copy()

valid_summary = (
    valid_data.groupby("RR_quartile", observed=False)
    .agg(
        n=(COUNT_COL, "size"),
        mean_count=(COUNT_COL, "mean"),
        sd_count=(COUNT_COL, "std"),
        median_count=(COUNT_COL, "median"),
        q1_count=(COUNT_COL, lambda x: x.quantile(0.25)),
        q3_count=(COUNT_COL, lambda x: x.quantile(0.75)),
        min_count=(COUNT_COL, "min"),
        max_count=(COUNT_COL, "max")
    )
    .reset_index()
)

print("\n=== COUNT BY RR QUARTILE: VALID P_MORPH ONLY ===")
print(valid_summary.round(4).to_string(index=False))


# ============================================================
# 8. SPEARMAN CORRELATION
# ============================================================

print("\n=== SPEARMAN CORRELATION ===")

rho_all, p_all = spearmanr(
    data[RR_COL],
    data[COUNT_COL],
    nan_policy="omit"
)

rho_valid, p_valid = spearmanr(
    valid_data[RR_COL],
    valid_data[COUNT_COL],
    nan_policy="omit"
)

print("All records:")
print("N =", data[[RR_COL, COUNT_COL]].dropna().shape[0])
print("Spearman rho =", rho_all)
print("p-value =", p_all)

print("\nValid P_Morph records only:")
print("N =", len(valid_data))
print("Spearman rho =", rho_valid)
print("p-value =", p_valid)


# ============================================================
# 9. KRUSKAL-WALLIS TEST AMONG VALID P_MORPH
# ============================================================

groups = [
    valid_data.loc[
        valid_data["RR_quartile"] == q,
        COUNT_COL
    ].dropna().values
    for q in ["Q1", "Q2", "Q3", "Q4"]
]

h_stat, kw_p = kruskal(*groups)

print("\n=== KRUSKAL-WALLIS TEST ===")
print("H statistic =", h_stat)
print("p-value =", kw_p)


# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

all_file = OUTPUT_DIR / "count_by_rr_all_records.csv"
valid_file = OUTPUT_DIR / "count_by_rr_valid_p_morph.csv"

all_summary.to_csv(all_file, index=False)
valid_summary.to_csv(valid_file, index=False)

print("\nSaved:")
print(all_file)
print(valid_file)

print("\n=== COMPLETED ===")
