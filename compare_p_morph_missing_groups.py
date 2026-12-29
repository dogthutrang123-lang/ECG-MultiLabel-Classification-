
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
META_FILE = ROOT / "data" / "ptbxl_database.csv"
SCP_FILE = ROOT / "data" / "scp_statements.csv"

OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading datasets...")

features = pd.read_csv(FEATURE_FILE)
metadata = pd.read_csv(META_FILE)
scp = pd.read_csv(SCP_FILE)

# Khôi phục tên cột mã SCP từ index đã xuất ra CSV
scp = scp.rename(columns={"Unnamed: 0": "scp_code"})

if "scp_code" not in scp.columns:
    raise ValueError("Không tìm thấy cột mã SCP trong scp_statements.csv")
print("Features:", features.shape)
print("Metadata:", metadata.shape)
print("SCP statements:", scp.shape)


# ============================================================
# 3. BUILD FIVE DIAGNOSTIC LABELS
# ============================================================

scp["diagnostic"] = scp["diagnostic"].fillna(0).astype(int)

diagnostic_map = (
    scp.loc[scp["diagnostic"] == 1, ["scp_code", "diagnostic_class"]]
    .drop_duplicates("scp_code")
)

target_labels = ["NORM", "MI", "STTC", "CD", "HYP"]

code_to_class = dict(
    zip(
        diagnostic_map["scp_code"],
        diagnostic_map["diagnostic_class"]
    )
)

def get_target_labels(code_string):
    import ast

    try:
        codes = ast.literal_eval(code_string)
    except (ValueError, SyntaxError, TypeError):
        return {label: 0 for label in target_labels}

    result = {label: 0 for label in target_labels}

    for code in codes:
        diagnostic_class = code_to_class.get(code)

        if diagnostic_class in result:
            result[diagnostic_class] = 1

    return result


label_data = metadata["scp_codes"].apply(get_target_labels)
label_df = pd.DataFrame(label_data.tolist(), index=metadata.index)

metadata = pd.concat([metadata, label_df], axis=1)

# Retain records with at least one target label
metadata["target_count"] = metadata[target_labels].sum(axis=1)
metadata = metadata.loc[metadata["target_count"] > 0].copy()


# ============================================================
# 4. MERGE FEATURES AND METADATA
# ============================================================

data = metadata.merge(
    features,
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("\nMerged target dataset:", data.shape)
print("Unique patients:", data["patient_id"].nunique())


# ============================================================
# 5. DEFINE MISSINGNESS GROUP
# ============================================================

if "P_Morph_I" not in data.columns:
    raise ValueError("P_Morph_I not found in ECGDeli features.")

data["P_Morph_missing"] = data["P_Morph_I"].isna()

data["Missing_Group"] = np.where(
    data["P_Morph_missing"],
    "Missing P_Morph",
    "Valid P_Morph"
)

print("\nGROUP COUNTS")
print(data["Missing_Group"].value_counts())


# ============================================================
# 6. DEFINE VARIABLES
# ============================================================

continuous_variables = [
    "age",
    "PQ_Int_Global",
    "PR_Int_Global",
    "P_Dur_Global",
    "QRS_Dur_Global",
    "QT_IntFramingham_Global",
    "QT_Int_Global",
    "RR_Mean_Global",
    "T_Dur_Global"
]

binary_variables = [
    "sex",
    "NORM",
    "MI",
    "STTC",
    "CD",
    "HYP"
]

# Age 300 represents age >= 90 in PTB-XL.
# Keep this information separate instead of treating 300 as a real age.
data["age_ge90"] = (data["age"] >= 300).astype(int)
data["age_capped90"] = data["age"].where(data["age"] < 300, 90)

continuous_variables = [
    "age_capped90"
] + continuous_variables[1:]

binary_variables = ["age_ge90"] + binary_variables


# ============================================================
# 7. DESCRIPTIVE SUMMARY
# ============================================================

summary_rows = []

for variable in continuous_variables:
    for group in ["Valid P_Morph", "Missing P_Morph"]:
        values = pd.to_numeric(
            data.loc[data["Missing_Group"] == group, variable],
            errors="coerce"
        ).dropna()

        summary_rows.append({
            "variable": variable,
            "type": "continuous",
            "group": group,
            "n": len(values),
            "missing_n": data.loc[
                data["Missing_Group"] == group, variable
            ].isna().sum(),
            "mean": values.mean(),
            "std": values.std(),
            "median": values.median(),
            "Q1": values.quantile(0.25),
            "Q3": values.quantile(0.75)
        })

for variable in binary_variables:
    for group in ["Valid P_Morph", "Missing P_Morph"]:
        subset = data.loc[data["Missing_Group"] == group, variable]
        valid = subset.dropna()

        summary_rows.append({
            "variable": variable,
            "type": "binary",
            "group": group,
            "n": len(valid),
            "missing_n": subset.isna().sum(),
            "mean": valid.mean(),
            "std": valid.std(),
            "median": np.nan,
            "Q1": np.nan,
            "Q3": np.nan
        })

summary = pd.DataFrame(summary_rows)


# ============================================================
# 8. STANDARDIZED MEAN DIFFERENCE (SMD)
# ============================================================

smd_rows = []

for variable in continuous_variables:
    group_valid = pd.to_numeric(
        data.loc[~data["P_Morph_missing"], variable],
        errors="coerce"
    ).dropna()

    group_missing = pd.to_numeric(
        data.loc[data["P_Morph_missing"], variable],
        errors="coerce"
    ).dropna()

    if len(group_valid) < 2 or len(group_missing) < 2:
        smd = np.nan
    else:
        pooled_sd = np.sqrt(
            (group_valid.var(ddof=1) + group_missing.var(ddof=1)) / 2
        )

        smd = (
            group_missing.mean() - group_valid.mean()
        ) / pooled_sd if pooled_sd > 0 else np.nan

    smd_rows.append({
        "variable": variable,
        "type": "continuous",
        "SMD": smd,
        "abs_SMD": abs(smd) if pd.notna(smd) else np.nan
    })


for variable in binary_variables:
    p_valid = data.loc[~data["P_Morph_missing"], variable].mean()
    p_missing = data.loc[data["P_Morph_missing"], variable].mean()

    denominator = np.sqrt(
        (
            p_valid * (1 - p_valid)
            + p_missing * (1 - p_missing)
        ) / 2
    )

    smd = (
        (p_missing - p_valid) / denominator
        if denominator > 0 else np.nan
    )

    smd_rows.append({
        "variable": variable,
        "type": "binary",
        "SMD": smd,
        "abs_SMD": abs(smd) if pd.notna(smd) else np.nan
    })


smd_table = pd.DataFrame(smd_rows)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

summary_file = OUTPUT_DIR / "p_morph_missing_group_summary.csv"
smd_file = OUTPUT_DIR / "p_morph_missing_group_smd.csv"

summary.to_csv(summary_file, index=False)
smd_table.to_csv(smd_file, index=False)


# ============================================================
# 10. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("GROUP SIZE")
print("=" * 70)

print(
    data.groupby("Missing_Group")["ecg_id"]
    .count()
)

print("\n" + "=" * 70)
print("DESCRIPTIVE SUMMARY")
print("=" * 70)

print(summary.round(4).to_string(index=False))

print("\n" + "=" * 70)
print("STANDARDIZED MEAN DIFFERENCE")
print("=" * 70)

print(
    smd_table.sort_values("abs_SMD", ascending=False)
    .round(4)
    .to_string(index=False)
)

print("\nSaved files:")
print(summary_file)
print(smd_file)

print("\n=== COMPLETED ===")
