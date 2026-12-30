
from pathlib import Path
import ast
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent

FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
META_FILE = ROOT / "data" / "ptbxl_database.csv"
SCP_FILE = ROOT / "data" / "scp_statements.csv"

OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

RR_COLUMNS = [
    "RR_Mean_Global",
    "RR_Mean_Global_iqr",
    "RR_Mean_Global_count",
]

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

features = pd.read_csv(FEATURE_FILE)
metadata = pd.read_csv(META_FILE)
scp = pd.read_csv(SCP_FILE)

scp = scp.rename(columns={"Unnamed: 0": "scp_code"})

required_feature_columns = [
    "ecg_id",
    "P_Morph_I",
    *RR_COLUMNS,
]

required_metadata_columns = [
    "ecg_id",
    "patient_id",
    "age",
    "sex",
    "scp_codes",
]

for col in required_feature_columns:
    if col not in features.columns:
        raise ValueError(f"Missing feature column: {col}")

for col in required_metadata_columns:
    if col not in metadata.columns:
        raise ValueError(f"Missing metadata column: {col}")

# --------------------------------------------------
# 2. Build five diagnostic labels
# --------------------------------------------------

diagnostic_map = scp.loc[
    (scp["diagnostic"] == 1)
    & scp["diagnostic_class"].isin(LABELS),
    ["scp_code", "diagnostic_class"]
].drop_duplicates()

code_to_class = dict(
    zip(
        diagnostic_map["scp_code"],
        diagnostic_map["diagnostic_class"]
    )
)

def parse_codes(value):
    if pd.isna(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, dict) else {}
    except (ValueError, SyntaxError):
        return {}

metadata["parsed_codes"] = metadata["scp_codes"].apply(parse_codes)

for label in LABELS:
    metadata[label] = metadata["parsed_codes"].apply(
        lambda codes: int(
            any(code_to_class.get(code) == label for code in codes)
        )
    )

metadata["n_target_labels"] = metadata[LABELS].sum(axis=1)

# Keep ECGs with at least one target label
metadata_target = metadata.loc[
    metadata["n_target_labels"] > 0
].copy()

# --------------------------------------------------
# 3. Merge features and metadata
# --------------------------------------------------

df = features.merge(
    metadata_target[
        [
            "ecg_id",
            "patient_id",
            "age",
            "sex",
            *LABELS,
        ]
    ],
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

# --------------------------------------------------
# 4. Construct missingness outcome
# --------------------------------------------------

df["P_Morph_missing"] = (
    df["P_Morph_I"].isna().astype(int)
)

# Age 300 represents age >= 90 in PTB-XL
df["age_ge90"] = (df["age"] == 300).astype(int)
df["age_adjusted"] = df["age"].where(
    df["age"] < 300,
    90
)

# Standardize continuous predictors
continuous_variables = [
    "age_adjusted",
    *RR_COLUMNS,
]

for col in continuous_variables:
    if df[col].isna().any():
        raise ValueError(f"Missing values found in {col}")

    sd = df[col].std(ddof=0)
    if sd == 0:
        raise ValueError(f"Zero variance in {col}")

    df[col + "_z"] = (
        df[col] - df[col].mean()
    ) / sd

df["age_z"] = df["age_adjusted_z"]

# --------------------------------------------------
# 5. Prepare complete-case model dataset
# --------------------------------------------------

model_columns = [
    "P_Morph_missing",
    "patient_id",
    "age_z",
    "age_ge90",
    "sex",
    *LABELS,
    *[col + "_z" for col in RR_COLUMNS],
]

model_df = df[model_columns].dropna().copy()

print("\n=== DATASET AUDIT ===")
print("Target ECG records:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("Model observations:", len(model_df))
print("Model patient clusters:", model_df["patient_id"].nunique())
print("P_Morph missing:", model_df["P_Morph_missing"].sum())
print("P_Morph valid:", (model_df["P_Morph_missing"] == 0).sum())

# --------------------------------------------------
# 6. Fit GEE logistic regression
# --------------------------------------------------

formula = (
    "P_Morph_missing ~ "
    "RR_Mean_Global_z + "
    "RR_Mean_Global_iqr_z + "
    "RR_Mean_Global_count_z + "
    "age_z + age_ge90 + sex + "
    "NORM + MI + STTC + CD + HYP"
)

model = smf.gee(
    formula=formula,
    groups="patient_id",
    data=model_df,
    family=sm.families.Binomial(),
    cov_struct=Exchangeable()
)

result = model.fit()

print("\n=== GEE MODEL SUMMARY ===")
print(result.summary())

# --------------------------------------------------
# 7. Convert coefficients to odds ratios
# --------------------------------------------------

params = result.params
conf = result.conf_int()
pvalues = result.pvalues

results = pd.DataFrame({
    "variable": params.index,
    "beta": params.values,
    "OR": np.exp(params.values),
    "CI_low": np.exp(conf.iloc[:, 0].values),
    "CI_high": np.exp(conf.iloc[:, 1].values),
    "p_value": pvalues.values,
})

# FDR correction for three RR predictors
rr_terms = [
    "RR_Mean_Global_z",
    "RR_Mean_Global_iqr_z",
    "RR_Mean_Global_count_z",
]

mask = results["variable"].isin(rr_terms)

results["q_value"] = np.nan
results.loc[mask, "q_value"] = multipletests(
    results.loc[mask, "p_value"],
    method="fdr_bh"
)[1]

print("\n=== ADJUSTED ODDS RATIOS ===")
print(results.to_string(index=False))

# --------------------------------------------------
# 8. Save outputs
# --------------------------------------------------

results.to_csv(
    OUTPUT_DIR / "gee_rr_predictors_results.csv",
    index=False
)

model_df.to_csv(
    OUTPUT_DIR / "gee_rr_predictors_model_data.csv",
    index=False
)

with open(
    OUTPUT_DIR / "gee_rr_predictors_summary.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(result.summary().as_text())

print("\nSaved results to:", OUTPUT_DIR)
print("=== COMPLETED ===")
