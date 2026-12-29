
from pathlib import Path
import ast

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parent

FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"
META_FILE = ROOT / "data" / "ptbxl_database.csv"
SCP_FILE = ROOT / "data" / "scp_statements.csv"

OUTPUT_DIR = ROOT / "results" / "p_morph_missingness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]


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
    features,
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("Original target records:", len(data))
print("Original unique patients:", data["patient_id"].nunique())


# ============================================================
# 4. SELECT ONE ECG PER PATIENT
# ============================================================

data = (
    data.sort_values("ecg_id")
    .drop_duplicates(subset="patient_id", keep="first")
    .copy()
)

print("\nONE ECG PER PATIENT")
print("Records:", len(data))
print("Unique patients:", data["patient_id"].nunique())


# ============================================================
# 5. CREATE RR QUARTILES
# ============================================================

data["RR_quartile"] = pd.qcut(
    data["RR_Mean_Global"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"],
    duplicates="drop"
)

print("\nRR QUARTILE COUNTS")
print(data["RR_quartile"].value_counts().sort_index())


# ============================================================
# 6. DEFINE OUTCOME AND COVARIATES
# ============================================================

data["P_Morph_missing"] = (
    data["P_Morph_I"].isna().astype(int)
)

data["age_ge90"] = (
    data["age"] >= 300
).astype(int)

data["age_model"] = data["age"].where(
    data["age"] < 300, 90
)

data["age_z"] = (
    data["age_model"] - data["age_model"].mean()
) / data["age_model"].std()

data["RR_Q1"] = (
    data["RR_quartile"] == "Q1"
).astype(int)

data["RR_Q2"] = (
    data["RR_quartile"] == "Q2"
).astype(int)

data["RR_Q3"] = (
    data["RR_quartile"] == "Q3"
).astype(int)


# ============================================================
# 7. LOGISTIC REGRESSION
# ============================================================

model_columns = [
    "P_Morph_missing",
    "RR_Q1", "RR_Q2", "RR_Q3",
    "age_z", "age_ge90", "sex",
    "NORM", "MI", "STTC", "CD", "HYP"
]

model_data = data[model_columns].dropna().copy()

print("\nModel observations:", len(model_data))

formula = (
    "P_Morph_missing ~ RR_Q1 + RR_Q2 + RR_Q3 "
    "+ age_z + age_ge90 + sex "
    "+ NORM + MI + STTC + CD + HYP"
)

model = sm.Logit.from_formula(
    formula,
    data=model_data
)

result = model.fit(
    method="newton",
    maxiter=200,
    disp=True
)

print("\n=== ONE-ECG-PER-PATIENT RR QUARTILE MODEL ===")
print(result.summary())


# ============================================================
# 8. EXTRACT ODDS RATIOS
# ============================================================

terms = [
    "RR_Q1", "RR_Q2", "RR_Q3",
    "age_z", "age_ge90", "sex",
    "NORM", "MI", "STTC", "CD", "HYP"
]

conf_int = result.conf_int()

rows = []

for term in terms:
    beta = result.params[term]
    ci_low, ci_high = conf_int.loc[term]

    rows.append({
        "variable": term,
        "beta": beta,
        "OR": np.exp(beta),
        "CI_low": np.exp(ci_low),
        "CI_high": np.exp(ci_high),
        "p_value": result.pvalues[term]
    })

results_df = pd.DataFrame(rows)


# ============================================================
# 9. FDR FOR THREE RR COMPARISONS
# ============================================================

rr_mask = results_df["variable"].isin(
    ["RR_Q1", "RR_Q2", "RR_Q3"]
)

results_df["q_value"] = np.nan

results_df.loc[rr_mask, "q_value"] = multipletests(
    results_df.loc[rr_mask, "p_value"],
    method="fdr_bh"
)[1]


# ============================================================
# 10. SAVE RESULTS
# ============================================================

output_file = (
    OUTPUT_DIR / "sensitivity_rr_quartile_one_ecg_per_patient.csv"
)

results_df.to_csv(output_file, index=False)


# ============================================================
# 11. PRINT RESULTS
# ============================================================

print("\n=== SENSITIVITY RR QUARTILE RESULTS ===")
print(
    results_df.round(6).to_string(index=False)
)

print("\nReference group: Q4 (highest RR)")
print("FDR correction: Q1, Q2, Q3 comparisons.")

print("\nSaved:", output_file)
print("=== COMPLETED ===")
