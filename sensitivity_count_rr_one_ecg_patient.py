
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

if "scp_code" not in scp.columns:
    raise ValueError("Missing scp_code in SCP statements.")

required = [COUNT_COL, MORPH_COL, RR_COL]

for col in required:
    if col not in features.columns:
        raise ValueError(f"Missing feature: {col}")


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

print("\nORIGINAL DATA")
print("ECG records:", len(data))
print("Unique patients:", data["patient_id"].nunique())


# ============================================================
# 4. SELECT ONE ECG PER PATIENT
# ============================================================

patient_data = (
    data.sort_values("ecg_id")
    .drop_duplicates(
        subset="patient_id",
        keep="first"
    )
    .copy()
)

print("\nONE ECG PER PATIENT")
print("ECG records:", len(patient_data))
print("Unique patients:", patient_data["patient_id"].nunique())


# ============================================================
# 5. COUNT AUDIT
# ============================================================

print("\nCOUNT AUDIT")

print("Count missing:", patient_data[COUNT_COL].isna().sum())
print("Count zero:", (patient_data[COUNT_COL] == 0).sum())
print("Count positive:", (patient_data[COUNT_COL] > 0).sum())

print(
    "P_Morph missing:",
    patient_data[MORPH_COL].isna().sum()
)

print(
    "P_Morph valid:",
    patient_data[MORPH_COL].notna().sum()
)

print(
    "Count zero but P_Morph valid:",
    (
        (patient_data[COUNT_COL] == 0)
        & patient_data[MORPH_COL].notna()
    ).sum()
)

print(
    "Count positive but P_Morph missing:",
    (
        (patient_data[COUNT_COL] > 0)
        & patient_data[MORPH_COL].isna()
    ).sum()
)


# ============================================================
# 6. SPEARMAN: ALL PATIENT RECORDS
# ============================================================

print("\n======================================")
print("SPEARMAN - ALL PATIENT RECORDS")
print("======================================")

all_valid_pairs = patient_data[
    [RR_COL, COUNT_COL]
].dropna()

rho_all, p_all = spearmanr(
    all_valid_pairs[RR_COL],
    all_valid_pairs[COUNT_COL]
)

print("N:", len(all_valid_pairs))
print("Spearman rho:", rho_all)
print("p-value:", p_all)


# ============================================================
# 7. SPEARMAN: VALID P_MORPH ONLY
# ============================================================

valid_data = patient_data.loc[
    patient_data[MORPH_COL].notna()
    & (patient_data[COUNT_COL] > 0)
].copy()

valid_pairs = valid_data[
    [RR_COL, COUNT_COL]
].dropna()

rho_valid, p_valid = spearmanr(
    valid_pairs[RR_COL],
    valid_pairs[COUNT_COL]
)

print("\n======================================")
print("SPEARMAN - VALID P_MORPH ONLY")
print("======================================")

print("N:", len(valid_pairs))
print("Spearman rho:", rho_valid)
print("p-value:", p_valid)


# ============================================================
# 8. RR QUARTILES
# ============================================================

patient_data["RR_quartile"] = pd.qcut(
    patient_data[RR_COL],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)

valid_data["RR_quartile"] = patient_data.loc[
    valid_data.index, "RR_quartile"
]


# ============================================================
# 9. COUNT DESCRIPTIVE STATISTICS
# ============================================================

summary = (
    valid_data.groupby(
        "RR_quartile",
        observed=False
    )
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

print("\n======================================")
print("COUNT BY RR QUARTILE")
print("VALID P_MORPH ONLY")
print("======================================")

print(summary.round(4).to_string(index=False))


# ============================================================
# 10. KRUSKAL-WALLIS
# ============================================================

groups = [
    valid_data.loc[
        valid_data["RR_quartile"] == q,
        COUNT_COL
    ].dropna().values
    for q in ["Q1", "Q2", "Q3", "Q4"]
]

h_stat, kw_p = kruskal(*groups)

print("\n======================================")
print("KRUSKAL-WALLIS TEST")
print("======================================")

print("H statistic:", h_stat)
print("p-value:", kw_p)


# ============================================================
# 11. SAVE RESULTS
# ============================================================

correlation_results = pd.DataFrame([
    {
        "analysis": "All_patient_records",
        "n": len(all_valid_pairs),
        "spearman_rho": rho_all,
        "p_value": p_all
    },
    {
        "analysis": "Valid_P_Morph_only",
        "n": len(valid_pairs),
        "spearman_rho": rho_valid,
        "p_value": p_valid
    }
])

correlation_file = (
    OUTPUT_DIR / "sensitivity_count_rr_patient_correlation.csv"
)

summary_file = (
    OUTPUT_DIR / "sensitivity_count_rr_patient_quartiles.csv"
)

correlation_results.to_csv(
    correlation_file,
    index=False
)

summary.to_csv(
    summary_file,
    index=False
)

print("\nSaved:")
print(correlation_file)
print(summary_file)

print("\n=== COMPLETED ===")
