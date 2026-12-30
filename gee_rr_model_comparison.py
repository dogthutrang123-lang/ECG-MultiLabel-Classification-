
from pathlib import Path
import ast
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = BASE_DIR / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
METADATA_FILE = BASE_DIR / "data" / "ptbxl_database.csv"
SCP_FILE = BASE_DIR / "data" / "scp_statements.csv"

OUTPUT_DIR = BASE_DIR / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

RR_VARIABLES = [
    "RR_Mean_Global",
    "RR_Mean_Global_iqr",
    "RR_Mean_Global_count"
]

AGE_COLUMN = "age"
SEX_COLUMN = "sex"
PATIENT_COLUMN = "patient_id"
ECG_COLUMN = "ecg_id"
OUTCOME_COLUMN = "P_Morph_I"

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("STEP 1: LOADING DATA")
print("=" * 65)

features = pd.read_csv(FEATURE_FILE)
metadata = pd.read_csv(METADATA_FILE)
scp = pd.read_csv(SCP_FILE)

if "Unnamed: 0" in scp.columns:
    scp = scp.rename(columns={"Unnamed: 0": "scp_code"})

required_scp_columns = {
    "scp_code", "diagnostic", "diagnostic_class"
}

if not required_scp_columns.issubset(scp.columns):
    raise ValueError(
        f"Missing SCP columns: "
        f"{required_scp_columns - set(scp.columns)}"
    )

required_feature_columns = {
    ECG_COLUMN, OUTCOME_COLUMN, *RR_VARIABLES
}

if not required_feature_columns.issubset(features.columns):
    raise ValueError(
        f"Missing feature columns: "
        f"{required_feature_columns - set(features.columns)}"
    )

required_metadata_columns = {
    ECG_COLUMN, PATIENT_COLUMN, AGE_COLUMN, SEX_COLUMN, "scp_codes"
}

if not required_metadata_columns.issubset(metadata.columns):
    raise ValueError(
        f"Missing metadata columns: "
        f"{required_metadata_columns - set(metadata.columns)}"
    )

print("Features:", features.shape)
print("Metadata:", metadata.shape)
print("SCP statements:", scp.shape)


# ============================================================
# 3. BUILD FIVE DIAGNOSTIC LABELS
# ============================================================

print("\n" + "=" * 65)
print("STEP 2: BUILDING DIAGNOSTIC LABELS")
print("=" * 65)

diagnostic_scp = scp[
    (scp["diagnostic"] == 1)
    & (scp["diagnostic_class"].isin(TARGET_LABELS))
].copy()

scp_to_class = dict(
    zip(
        diagnostic_scp["scp_code"].astype(str),
        diagnostic_scp["diagnostic_class"].astype(str)
    )
)


def parse_scp_codes(value):
    if pd.isna(value):
        return {}

    if isinstance(value, dict):
        return value

    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def get_diagnostic_labels(value):
    codes = parse_scp_codes(value)
    labels = set()

    for code in codes.keys():
        label = scp_to_class.get(str(code))

        if label in TARGET_LABELS:
            labels.add(label)

    return {
        label: int(label in labels)
        for label in TARGET_LABELS
    }


label_data = metadata["scp_codes"].apply(get_diagnostic_labels)

label_df = pd.DataFrame(
    label_data.tolist(),
    index=metadata.index
)

metadata = pd.concat([metadata, label_df], axis=1)

# Keep ECGs with at least one target diagnostic label.
metadata = metadata[
    metadata[TARGET_LABELS].sum(axis=1) > 0
].copy()

print("ECGs with target labels:", len(metadata))

for label in TARGET_LABELS:
    print(f"{label}: {metadata[label].sum()}")


# ============================================================
# 4. MERGE FEATURES AND METADATA
# ============================================================

print("\n" + "=" * 65)
print("STEP 3: MERGING DATA")
print("=" * 65)

if features[ECG_COLUMN].duplicated().any():
    raise ValueError("Duplicate ecg_id found in feature data.")

if metadata[ECG_COLUMN].duplicated().any():
    raise ValueError("Duplicate ecg_id found in metadata.")

data = metadata.merge(
    features,
    on=ECG_COLUMN,
    how="inner",
    validate="one_to_one"
)

print("Merged ECGs:", len(data))
print("Unique patients:", data[PATIENT_COLUMN].nunique())


# ============================================================
# 5. DEFINE OUTCOME AND COVARIATES
# ============================================================

print("\n" + "=" * 65)
print("STEP 4: PREPARING VARIABLES")
print("=" * 65)

# Outcome:
# 1 = P_Morph_I is missing
# 0 = P_Morph_I is available

data["P_Morph_Missing"] = data[OUTCOME_COLUMN].isna().astype(int)

# Convert numerical variables.
numeric_columns = RR_VARIABLES + [
    AGE_COLUMN,
    SEX_COLUMN
] + TARGET_LABELS

for col in numeric_columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Age >= 90 is represented by 300 in PTB-XL.
# Preserve this information using a separate indicator.
data["age_ge90"] = (
    data[AGE_COLUMN] >= 90
).astype(float)

# Cap age at 90 for continuous age analysis.
data["age_capped"] = data[AGE_COLUMN].clip(upper=90)

# Standardize continuous predictors.
def z_score(series):
    sd = series.std(ddof=0)

    if pd.isna(sd) or sd == 0:
        raise ValueError(f"Cannot standardize {series.name}")

    return (series - series.mean()) / sd


for col in RR_VARIABLES:
    data[col + "_z"] = z_score(data[col])

data["age_z"] = z_score(data["age_capped"])

# Use exactly the same complete-case sample for all models.
analysis_columns = (
    ["P_Morph_Missing", PATIENT_COLUMN]
    + [col + "_z" for col in RR_VARIABLES]
    + ["age_z", "age_ge90", SEX_COLUMN]
    + TARGET_LABELS
)

analysis_data = data[analysis_columns].dropna().copy()

analysis_data[SEX_COLUMN] = analysis_data[SEX_COLUMN].astype(float)

print("Complete-case ECGs:", len(analysis_data))
print(
    "Unique patients:",
    analysis_data[PATIENT_COLUMN].nunique()
)

print(
    "P_Morph missing:",
    analysis_data["P_Morph_Missing"].sum()
)

print(
    "P_Morph available:",
    (analysis_data["P_Morph_Missing"] == 0).sum()
)


# ============================================================
# 6. DEFINE THREE GEE MODELS
# ============================================================

MODEL_SPECS = {
    "Model_A_RR_Mean": [
        "RR_Mean_Global_z",
        "RR_Mean_Global_iqr_z"
    ],

    "Model_B_RR_Count": [
        "RR_Mean_Global_count_z",
        "RR_Mean_Global_iqr_z"
    ],

    "Model_C_Full": [
        "RR_Mean_Global_z",
        "RR_Mean_Global_count_z",
        "RR_Mean_Global_iqr_z"
    ]
}

COMMON_COVARIATES = [
    "age_z",
    "age_ge90",
    SEX_COLUMN
] + TARGET_LABELS


# ============================================================
# 7. FIT GEE MODELS
# ============================================================

print("\n" + "=" * 65)
print("STEP 5: FITTING GEE MODELS")
print("=" * 65)

all_results = []
model_summaries = {}

for model_name, rr_predictors in MODEL_SPECS.items():

    print("\n" + "-" * 65)
    print("FITTING:", model_name)
    print("-" * 65)

    predictors = rr_predictors + COMMON_COVARIATES

    X = analysis_data[predictors].astype(float).copy()
    X = sm.add_constant(X, has_constant="add")

    y = analysis_data["P_Morph_Missing"].astype(float)

    groups = analysis_data[PATIENT_COLUMN]

    model = GEE(
        endog=y,
        exog=X,
        groups=groups,
        family=sm.families.Binomial(),
        cov_struct=Exchangeable()
    )

    result = model.fit(
        maxiter=100,
        cov_type="robust"
    )

    model_summaries[model_name] = result

    print("Converged:", result.converged)
    print("ECGs:", int(result.nobs))
    print("Patient clusters:", groups.nunique())
    print("Iterations:", result.fit_history.get("iteration"))

    # Extract coefficients.
    params = result.params
    standard_errors = result.bse
    p_values = result.pvalues

    lower_ci = params - 1.96 * standard_errors
    upper_ci = params + 1.96 * standard_errors

    # FDR correction across all non-intercept predictors
    # within this individual model.
    non_intercept = [
        name for name in params.index
        if name != "const"
    ]

    q_values = pd.Series(
        np.nan,
        index=params.index,
        dtype=float
    )

    if non_intercept:
        adjusted = multipletests(
            p_values.loc[non_intercept].values,
            method="fdr_bh"
        )[1]

        q_values.loc[non_intercept] = adjusted

    for variable in params.index:

        row = {
            "model": model_name,
            "variable": variable,
            "beta": params[variable],
            "SE_robust": standard_errors[variable],
            "OR": np.exp(params[variable]),
            "CI95_lower_OR": np.exp(lower_ci[variable]),
            "CI95_upper_OR": np.exp(upper_ci[variable]),
            "p_value": p_values[variable],
            "q_value": q_values[variable],
            "N_ECG": int(result.nobs),
            "N_patients": groups.nunique(),
            "converged": result.converged
        }

        all_results.append(row)

    print("\nModel coefficients:")
    print(
        pd.DataFrame([
            {
                "Variable": variable,
                "OR": np.exp(params[variable]),
                "CI95": (
                    f"{np.exp(lower_ci[variable]):.3f} - "
                    f"{np.exp(upper_ci[variable]):.3f}"
                ),
                "p": p_values[variable],
                "q": q_values[variable]
            }
            for variable in params.index
        ]).to_string(index=False)
    )


# ============================================================
# 8. SAVE RESULTS
# ============================================================

print("\n" + "=" * 65)
print("STEP 6: SAVING RESULTS")
print("=" * 65)

results_df = pd.DataFrame(all_results)

results_file = OUTPUT_DIR / "gee_rr_model_comparison_results.csv"

results_df.to_csv(
    results_file,
    index=False,
    encoding="utf-8-sig"
)

# Save a concise comparison of the three RR models.
rr_comparison = results_df[
    results_df["variable"].isin([
        "RR_Mean_Global_z",
        "RR_Mean_Global_count_z",
        "RR_Mean_Global_iqr_z"
    ])
].copy()

comparison_file = OUTPUT_DIR / "gee_rr_model_comparison_rr_only.csv"

rr_comparison.to_csv(
    comparison_file,
    index=False,
    encoding="utf-8-sig"
)

# Save the analysis dataset for reproducibility.
data_file = OUTPUT_DIR / "gee_rr_model_comparison_analysis_data.csv"

analysis_data.to_csv(
    data_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. PRINT FINAL COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("FINAL RR MODEL COMPARISON")
print("=" * 65)

display_columns = [
    "model",
    "variable",
    "OR",
    "CI95_lower_OR",
    "CI95_upper_OR",
    "p_value",
    "q_value"
]

print(
    rr_comparison[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6g}"
    )
)

print("\nSaved files:")
print(results_file)
print(comparison_file)
print(data_file)

print("\n" + "=" * 65)
print("ALL MODELS COMPLETED")
print("=" * 65)
