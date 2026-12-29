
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

RR_COL = "RR_Mean_Global"
COUNT_COL = "P_Morph_I_count"
MORPH_COL = "P_Morph_I"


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

required = [RR_COL, COUNT_COL, MORPH_COL]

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
    features[["ecg_id", RR_COL, COUNT_COL, MORPH_COL]],
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("\nDATA OVERVIEW")
print("Target ECG records:", len(data))
print("Unique patients:", data["patient_id"].nunique())


# ============================================================
# 4. SELECT VALID P_MORPH RECORDS
# ============================================================

valid = data.loc[
    data[MORPH_COL].notna()
    & (data[COUNT_COL] > 0)
].copy()

print("\nVALID P_MORPH RECORDS")
print("Records:", len(valid))
print("Unique patients:", valid["patient_id"].nunique())


# ============================================================
# 5. CALCULATE RR × COUNT
# ============================================================

valid["RR_Count_Product"] = (
    valid[RR_COL] * valid[COUNT_COL]
)

print("\nPRODUCT SUMMARY")
print(
    valid["RR_Count_Product"].describe(
        percentiles=[0.25, 0.50, 0.75]
    ).round(3)
)


# ============================================================
# 6. RR QUARTILES
# ============================================================

valid["RR_quartile"] = pd.qcut(
    valid[RR_COL],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)


# ============================================================
# 7. PRODUCT BY RR QUARTILE
# ============================================================

summary = (
    valid.groupby("RR_quartile", observed=False)
    .agg(
        n=("RR_Count_Product", "size"),
        rr_mean=(RR_COL, "mean"),
        rr_median=(RR_COL, "median"),
        count_mean=(COUNT_COL, "mean"),
        count_median=(COUNT_COL, "median"),
        product_mean=("RR_Count_Product", "mean"),
        product_sd=("RR_Count_Product", "std"),
        product_median=("RR_Count_Product", "median"),
        product_q1=("RR_Count_Product", lambda x: x.quantile(0.25)),
        product_q3=("RR_Count_Product", lambda x: x.quantile(0.75)),
        product_min=("RR_Count_Product", "min"),
        product_max=("RR_Count_Product", "max")
    )
    .reset_index()
)

summary["product_cv_pct"] = (
    summary["product_sd"] / summary["product_mean"] * 100
)

print("\n=== RR × COUNT BY QUARTILE ===")
print(summary.round(3).to_string(index=False))


# ============================================================
# 8. SPEARMAN CORRELATIONS
# ============================================================

print("\n=== SPEARMAN CORRELATIONS ===")

rho_rr_count, p_rr_count = spearmanr(
    valid[RR_COL],
    valid[COUNT_COL]
)

rho_rr_product, p_rr_product = spearmanr(
    valid[RR_COL],
    valid["RR_Count_Product"]
)

print("\nRR vs Count:")
print("Spearman rho:", rho_rr_count)
print("p-value:", p_rr_count)

print("\nRR vs RR × Count:")
print("Spearman rho:", rho_rr_product)
print("p-value:", p_rr_product)


# ============================================================
# 9. KRUSKAL-WALLIS ON PRODUCT
# ============================================================

groups = [
    valid.loc[
        valid["RR_quartile"] == q,
        "RR_Count_Product"
    ].values
    for q in ["Q1", "Q2", "Q3", "Q4"]
]

h_stat, kw_p = kruskal(*groups)

print("\n=== KRUSKAL-WALLIS: RR × COUNT ===")
print("H statistic:", h_stat)
print("p-value:", kw_p)


# ============================================================
# 10. PATIENT-LEVEL SENSITIVITY
# ============================================================

patient_data = (
    data.sort_values("ecg_id")
    .drop_duplicates("patient_id", keep="first")
    .copy()
)

patient_valid = patient_data.loc[
    patient_data[MORPH_COL].notna()
    & (patient_data[COUNT_COL] > 0)
].copy()

patient_valid["RR_Count_Product"] = (
    patient_valid[RR_COL] * patient_valid[COUNT_COL]
)

rho_patient, p_patient = spearmanr(
    patient_valid[RR_COL],
    patient_valid["RR_Count_Product"]
)

print("\n=== ONE ECG PER PATIENT ===")
print("Valid records:", len(patient_valid))
print("Unique patients:", patient_valid["patient_id"].nunique())
print("RR vs RR × Count Spearman rho:", rho_patient)
print("p-value:", p_patient)


# ============================================================
# 11. SAVE OUTPUTS
# ============================================================

summary_file = (
    OUTPUT_DIR / "rr_count_product_by_quartile.csv"
)

valid_file = (
    OUTPUT_DIR / "rr_count_product_record_level.csv"
)

patient_file = (
    OUTPUT_DIR / "rr_count_product_patient_level.csv"
)

summary.to_csv(summary_file, index=False)

valid[
    [
        "ecg_id",
        "patient_id",
        RR_COL,
        COUNT_COL,
        "RR_Count_Product",
        "RR_quartile"
    ]
].to_csv(valid_file, index=False)

patient_valid[
    [
        "ecg_id",
        "patient_id",
        RR_COL,
        COUNT_COL,
        "RR_Count_Product"
    ]
].to_csv(patient_file, index=False)

print("\nSaved:")
print(summary_file)
print(valid_file)
print(patient_file)

print("\n=== COMPLETED ===")
