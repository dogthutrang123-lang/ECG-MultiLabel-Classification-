
import pandas as pd
import ast

# Load source data
d = pd.read_csv(
    "data/ptbxl_database.csv",
    low_memory=False
)

s = pd.read_csv(
    "data/scp_statements.csv",
    index_col=0
)

e = pd.read_csv(
    "data/ptbxl_plus/ecgdeli_features.csv"
)

labels = ["NORM", "MI", "STTC", "CD", "HYP"]

# Build diagnostic mapping
mapping = s[
    (s["diagnostic"] == 1) &
    (s["diagnostic_class"].isin(labels))
]["diagnostic_class"].to_dict()

codes = d["scp_codes"].apply(
    lambda x: ast.literal_eval(x)
    if isinstance(x, str) else {}
)

y = pd.DataFrame({
    label: codes.apply(
        lambda row: any(
            mapping.get(code) == label
            for code in row
        )
    )
    for label in labels
})

# Merge ECGDeli
f = d[["ecg_id", "patient_id"]].join(y)

f = f.merge(
    e,
    on="ecg_id",
    validate="one_to_one"
)

# Filter target ECGs
f = f[f[labels].any(axis=1)].copy()

# Select only primary categorical features
categorical = [
    c for c in f.columns
    if c.startswith("P_Morph_")
    and not c.endswith("_iqr")
    and not c.endswith("_count")
]

categorical.append("HA__Global")

print("=== TARGET DATA ===")
print("ECG records:", len(f))
print("Unique patients:", f["patient_id"].nunique())

print("\n=== CATEGORICAL FEATURE AUDIT ===")

for col in categorical:

    print("\n", col)

    counts = f[col].value_counts(
        dropna=False
    ).sort_index()

    print(counts.to_string())

    print(
        "Valid:", f[col].notna().sum(),
        "| Missing:", f[col].isna().sum(),
        "| Categories:", f[col].nunique(dropna=True)
    )
