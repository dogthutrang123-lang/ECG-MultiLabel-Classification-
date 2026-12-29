
from pathlib import Path
import ast

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
META_FILE = ROOT / "data" / "ptbxl_database.csv"
SCP_FILE = ROOT / "data" / "scp_statements.csv"

OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LEADS = [
    "I", "II", "III",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "aVF", "aVL", "aVR"
]

TARGET_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading datasets...")

features = pd.read_csv(FEATURE_FILE)
metadata = pd.read_csv(META_FILE)
scp = pd.read_csv(SCP_FILE)

scp = scp.rename(columns={"Unnamed: 0": "scp_code"})

if "scp_code" not in scp.columns:
    raise ValueError("Cannot find scp_code in SCP statements.")


# ============================================================
# 2. BUILD TARGET LABELS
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

    result = {label: 0 for label in TARGET_LABELS}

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
    metadata[TARGET_LABELS].sum(axis=1) > 0
].copy()


# ============================================================
# 3. MERGE TARGET DATA
# ============================================================

data = metadata.merge(
    features,
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("\nTarget ECG records:", len(data))
print("Unique patients:", data["patient_id"].nunique())


# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = ["RR_Mean_Global"]

for lead in LEADS:
    required_columns.extend([
        f"P_Morph_{lead}",
        f"P_Morph_{lead}_iqr",
        f"P_Morph_{lead}_count"
    ])

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns: " + str(missing_columns)
    )


# ============================================================
# 5. RR DISTRIBUTION BY P_MORPH STATUS
# ============================================================

rr_rows = []

for lead in LEADS:
    feature = f"P_Morph_{lead}"

    for status, mask in [
        ("Valid P_Morph", data[feature].notna()),
        ("Missing P_Morph", data[feature].isna())
    ]:
        values = data.loc[mask, "RR_Mean_Global"].dropna()

        rr_rows.append({
            "lead": lead,
            "status": status,
            "n": len(values),
            "RR_mean": values.mean(),
            "RR_std": values.std(),
            "RR_median": values.median(),
            "RR_Q1": values.quantile(0.25),
            "RR_Q3": values.quantile(0.75)
        })

rr_summary = pd.DataFrame(rr_rows)


# ============================================================
# 6. COUNT DISTRIBUTION BY P_MORPH STATUS
# ============================================================

count_rows = []

for lead in LEADS:
    feature = f"P_Morph_{lead}"
    count_feature = f"P_Morph_{lead}_count"

    for status, mask in [
        ("Valid P_Morph", data[feature].notna()),
        ("Missing P_Morph", data[feature].isna())
    ]:
        values = data.loc[mask, count_feature].dropna()

        count_rows.append({
            "lead": lead,
            "status": status,
            "n": len(values),
            "count_mean": values.mean(),
            "count_std": values.std(),
            "count_median": values.median(),
            "count_Q1": values.quantile(0.25),
            "count_Q3": values.quantile(0.75),
            "count_min": values.min(),
            "count_max": values.max()
        })

count_summary = pd.DataFrame(count_rows)


# ============================================================
# 7. IQR DISTRIBUTION
# ============================================================

iqr_rows = []

for lead in LEADS:
    feature = f"P_Morph_{lead}"
    iqr_feature = f"P_Morph_{lead}_iqr"

    for status, mask in [
        ("Valid P_Morph", data[feature].notna()),
        ("Missing P_Morph", data[feature].isna())
    ]:
        values = data.loc[mask, iqr_feature].dropna()

        iqr_rows.append({
            "lead": lead,
            "status": status,
            "n": len(values),
            "iqr_mean": values.mean(),
            "iqr_std": values.std(),
            "iqr_median": values.median(),
            "iqr_Q1": values.quantile(0.25),
            "iqr_Q3": values.quantile(0.75)
        })

iqr_summary = pd.DataFrame(iqr_rows)


# ============================================================
# 8. MISSINGNESS RATE BY RR QUARTILE
# ============================================================

rr_data = data[["RR_Mean_Global", "P_Morph_I"]].dropna(
    subset=["RR_Mean_Global"]
).copy()

rr_data["RR_quartile"] = pd.qcut(
    rr_data["RR_Mean_Global"],
    q=4,
    labels=["Q1 lowest RR", "Q2", "Q3", "Q4 highest RR"],
    duplicates="drop"
)

quartile_summary = (
    rr_data.groupby("RR_quartile", observed=False)
    .agg(
        n=("P_Morph_I", "size"),
        missing_n=("P_Morph_I", lambda x: x.isna().sum()),
        valid_n=("P_Morph_I", lambda x: x.notna().sum())
    )
    .reset_index()
)

quartile_summary["missing_percent"] = (
    quartile_summary["missing_n"]
    / quartile_summary["n"] * 100
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

outputs = {
    "rr_by_lead_and_status.csv": rr_summary,
    "count_by_lead_and_status.csv": count_summary,
    "iqr_by_lead_and_status.csv": iqr_summary,
    "missingness_by_rr_quartile.csv": quartile_summary
}

for filename, frame in outputs.items():
    frame.to_csv(OUTPUT_DIR / filename, index=False)


# ============================================================
# 10. PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)
print("RR DISTRIBUTION BY LEAD AND P_MORPH STATUS")
print("=" * 75)
print(rr_summary.round(4).to_string(index=False))

print("\n" + "=" * 75)
print("COUNT DISTRIBUTION BY LEAD AND P_MORPH STATUS")
print("=" * 75)
print(count_summary.round(4).to_string(index=False))

print("\n" + "=" * 75)
print("IQR DISTRIBUTION BY LEAD AND P_MORPH STATUS")
print("=" * 75)
print(iqr_summary.round(4).to_string(index=False))

print("\n" + "=" * 75)
print("P_MORPH MISSINGNESS BY RR QUARTILE")
print("=" * 75)
print(quartile_summary.round(4).to_string(index=False))

print("\nSaved files:")
for filename in outputs:
    print(OUTPUT_DIR / filename)

print("\n=== COMPLETED ===")
