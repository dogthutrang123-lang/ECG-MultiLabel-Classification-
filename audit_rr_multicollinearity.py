
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
META_FILE = ROOT / "data" / "ptbxl_database.csv"

df = pd.read_csv(FEATURE_FILE)
meta = pd.read_csv(META_FILE)

# Restrict to the 5-label research cohort
scp = pd.read_csv(ROOT / "data" / "scp_statements.csv")
scp = scp.rename(columns={"Unnamed: 0": "scp_code"})

labels = ["NORM", "MI", "STTC", "CD", "HYP"]

mapping = dict(zip(
    scp.loc[
        (scp["diagnostic"] == 1)
        & scp["diagnostic_class"].isin(labels),
        "scp_code"
    ],
    scp.loc[
        (scp["diagnostic"] == 1)
        & scp["diagnostic_class"].isin(labels),
        "diagnostic_class"
    ]
))

import ast

def parse_codes(value):
    if pd.isna(value):
        return {}
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, dict) else {}
    except (ValueError, SyntaxError):
        return {}

meta["parsed_codes"] = meta["scp_codes"].apply(parse_codes)

for label in labels:
    meta[label] = meta["parsed_codes"].apply(
        lambda x: int(any(mapping.get(k) == label for k in x))
    )

meta["n_labels"] = meta[labels].sum(axis=1)
meta = meta.loc[meta["n_labels"] > 0]

df = df.merge(
    meta[["ecg_id", "patient_id"]],
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

variables = [
    "RR_Mean_Global",
    "RR_Mean_Global_iqr",
    "RR_Mean_Global_count"
]

data = df[variables].dropna()

print("\n=== SAMPLE SIZE ===")
print("N:", len(data))

print("\n=== PEARSON CORRELATION ===")
print(data.corr(method="pearson").to_string())

print("\n=== SPEARMAN CORRELATION ===")
print(data.corr(method="spearman").to_string())

# VIF
X = data.copy()

for col in variables:
    X[col] = (
        X[col] - X[col].mean()
    ) / X[col].std(ddof=0)

X = add_constant(X)

vif_results = []

for i, col in enumerate(X.columns):
    if col == "const":
        continue

    vif_results.append({
        "variable": col,
        "VIF": variance_inflation_factor(X.values, i)
    })

print("\n=== VIF ===")
print(pd.DataFrame(vif_results).to_string(index=False))

# Pairwise correlation between RR mean and count
print("\n=== RR MEAN vs RR COUNT ===")
print(
    data[["RR_Mean_Global", "RR_Mean_Global_count"]]
    .describe()
    .to_string()
)

print("\n=== COMPLETED ===")
