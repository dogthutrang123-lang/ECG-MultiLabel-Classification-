
import ast
import pandas as pd

BASE = "data"

DB_PATH = f"{BASE}/ptbxl_database.csv"
SCP_PATH = f"{BASE}/scp_statements.csv"
ECGDELI_PATH = f"{BASE}/ptbxl_plus/ecgdeli_features.csv"

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

LEADS = [
    "I", "II", "III",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "aVF", "aVL", "aVR"
]

# 1. Load data
db = pd.read_csv(DB_PATH)
scp = pd.read_csv(SCP_PATH, index_col=0)
features = pd.read_csv(ECGDELI_PATH)

# 2. Parse SCP codes
def parse_codes(value):
    if pd.isna(value):
        return {}
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return {}

codes = db["scp_codes"].apply(parse_codes)

diagnostic_map = scp.loc[
    scp["diagnostic"] == 1,
    "diagnostic_class"
].to_dict()

for label in LABELS:
    db[label] = codes.apply(
        lambda x: int(
            any(
                diagnostic_map.get(code) == label
                for code in x
            )
        )
    )

# 3. Filter target records
db["target_count"] = db[LABELS].sum(axis=1)
target_db = db[db["target_count"] > 0].copy()

target = target_db.merge(
    features,
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

assert len(target) == 21388
assert target["patient_id"].nunique() == 18617

# 4. Audit missingness by label
rows = []

for label in LABELS:
    group = target[target[label] == 1]

    for lead in LEADS:
        col = f"P_Morph_{lead}"

        valid = group[col].notna().sum()
        missing = group[col].isna().sum()
        total = len(group)

        rows.append({
            "label": label,
            "lead": lead,
            "total_records": total,
            "valid_records": valid,
            "missing_records": missing,
            "valid_percent": valid / total * 100,
            "missing_percent": missing / total * 100
        })

result = pd.DataFrame(rows)

# 5. Print summary
print("=== TARGET DATA ===")
print("ECG records:", len(target))
print("Unique patients:", target["patient_id"].nunique())

print("\n=== P_MORPH MISSINGNESS BY LABEL ===")

for label in LABELS:
    sub = result[result["label"] == label]

    print(f"\n--- {label} ---")
    print("Total ECG:", sub["total_records"].iloc[0])
    print("Mean valid (%):", round(sub["valid_percent"].mean(), 2))
    print("Mean missing (%):", round(sub["missing_percent"].mean(), 2))

    print(
        sub[
            ["lead", "valid_records", "missing_records",
             "valid_percent", "missing_percent"]
        ].to_string(index=False)
    )

# 6. Save output
result.to_csv(
    "audit_p_morph_missing_by_label.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: audit_p_morph_missing_by_label.csv")
print("=== COMPLETED ===")
