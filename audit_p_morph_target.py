
import ast
import pandas as pd
import numpy as np

# ==================================================
# 1. FILE PATHS
# ==================================================
BASE = "data"

DB_PATH = f"{BASE}/ptbxl_database.csv"
SCP_PATH = f"{BASE}/scp_statements.csv"
ECGDELI_PATH = f"{BASE}/ptbxl_plus/ecgdeli_features.csv"

TARGET_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

LEADS = [
    "I", "II", "III",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "aVF", "aVL", "aVR"
]

# ==================================================
# 2. LOAD DATA
# ==================================================
print("Loading source data...")

db = pd.read_csv(DB_PATH)
scp = pd.read_csv(SCP_PATH, index_col=0)
features = pd.read_csv(ECGDELI_PATH)

# ==================================================
# 3. BUILD TARGET LABELS
# ==================================================
def parse_codes(value):
    if pd.isna(value):
        return {}
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return {}

scp_codes = db["scp_codes"].apply(parse_codes)

diagnostic_map = scp.loc[
    scp["diagnostic"] == 1,
    "diagnostic_class"
].to_dict()

for label in TARGET_LABELS:
    db[label] = scp_codes.apply(
        lambda codes: int(
            any(
                diagnostic_map.get(code) == label
                for code in codes
            )
        )
    )

# ==================================================
# 4. FILTER TARGET ECG RECORDS
# ==================================================
db["target_count"] = db[TARGET_LABELS].sum(axis=1)

target_db = db[db["target_count"] > 0].copy()

target = target_db.merge(
    features,
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("\n=== TARGET DATA VALIDATION ===")
print("Target ECG records:", len(target))
print("Unique patients:", target["patient_id"].nunique())
print("Unique ECG IDs:", target["ecg_id"].nunique())

assert len(target) == 21388
assert target["patient_id"].nunique() == 18617
assert target["ecg_id"].nunique() == 21388

# ==================================================
# 5. AUDIT P_MORPH, IQR AND COUNT
# ==================================================
summary = []

print("\n=== P_MORPH AUDIT ON TARGET DATA ===")

for lead in LEADS:
    feature = f"P_Morph_{lead}"
    iqr_col = f"{feature}_iqr"
    count_col = f"{feature}_count"

    required = [feature, iqr_col, count_col]

    missing_columns = [
        col for col in required
        if col not in target.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    temp = target[required].copy()

    valid = temp.dropna(subset=[feature])

    print(f"\n--- {feature} ---")
    print("Valid:", len(valid))
    print("Missing:", temp[feature].isna().sum())
    print("Unique median values:", valid[feature].nunique())

    print("\nMedian value frequencies:")
    print(valid[feature].value_counts().sort_index())

    print("\nIQR statistics:")
    print(valid[iqr_col].describe())

    print("\nCount statistics:")
    print(valid[count_col].describe())

    print(
        "\nMissing primary but non-missing IQR:",
        (
            temp[feature].isna()
            & temp[iqr_col].notna()
        ).sum()
    )

    print(
        "Missing primary but non-missing Count:",
        (
            temp[feature].isna()
            & temp[count_col].notna()
        ).sum()
    )

    summary.append({
        "feature": feature,
        "valid": valid[feature].notna().sum(),
        "missing": temp[feature].isna().sum(),
        "unique_median_values": valid[feature].nunique(),
        "median_of_median": valid[feature].median(),
        "mean_IQR": valid[iqr_col].mean(),
        "median_IQR": valid[iqr_col].median(),
        "mean_count": valid[count_col].mean(),
        "median_count": valid[count_col].median(),
        "min_count": valid[count_col].min(),
        "max_count": valid[count_col].max()
    })

# ==================================================
# 6. SAVE SUMMARY
# ==================================================
summary_df = pd.DataFrame(summary)

output_path = "audit_p_morph_target_summary.csv"
summary_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n=== FINAL SUMMARY ===")
print(summary_df.to_string(index=False))

print("\nSaved:", output_path)
print("=== AUDIT COMPLETED ===")
