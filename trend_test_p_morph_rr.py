
from pathlib import Path
import ast

import numpy as np
import pandas as pd
import statsmodels.api as sm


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
# 3. MERGE FEATURES AND METADATA
# ============================================================

data = metadata.merge(
    features,
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("Target ECG records:", len(data))
print("Unique patients:", data["patient_id"].nunique())


# ============================================================
# 4. DEFINE OUTCOME AND COVARIATES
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

COVARIATES = [
    "age_z",
    "age_ge90",
    "sex",
    "NORM",
    "MI",
    "STTC",
    "CD",
    "HYP"
]


# ============================================================
# 5. FUNCTION: EXTRACT TREND MODEL RESULTS
# ============================================================

def extract_result(model_name, result):
    beta = result.params["RR_quartile_order"]
    ci_low, ci_high = result.conf_int().loc[
        "RR_quartile_order"
    ]

    return {
        "model": model_name,
        "n_observations": int(result.nobs),
        "beta_per_quartile": beta,
        "OR_per_quartile": np.exp(beta),
        "CI_low": np.exp(ci_low),
        "CI_high": np.exp(ci_high),
        "p_value": result.pvalues["RR_quartile_order"]
    }


results = []


# ============================================================
# 6. GEE TREND TEST: ALL ECG RECORDS
# ============================================================

print("\n======================================")
print("GEE TREND TEST - ALL ECG RECORDS")
print("======================================")

gee_data = data.copy()

gee_data["RR_quartile"] = pd.qcut(
    gee_data["RR_Mean_Global"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)

gee_data["RR_quartile_order"] = (
    gee_data["RR_quartile"]
    .map({"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4})
    .astype(float)
)

print("\nMissing P_Morph by RR quartile:")
print(
    gee_data.groupby(
        "RR_quartile",
        observed=False
    )["P_Morph_missing"].agg(
        ["count", "mean"]
    )
)

gee_formula = (
    "P_Morph_missing ~ RR_quartile_order "
    "+ age_z + age_ge90 + sex "
    "+ NORM + MI + STTC + CD + HYP"
)

gee_model = sm.GEE.from_formula(
    gee_formula,
    groups="patient_id",
    data=gee_data,
    family=sm.families.Binomial(),
    cov_struct=sm.cov_struct.Exchangeable()
)

gee_result = gee_model.fit()

print("\nGEE MODEL SUMMARY")
print(gee_result.summary())

results.append(
    extract_result("GEE_all_ECGs", gee_result)
)


# ============================================================
# 7. LOGISTIC TREND TEST: ONE ECG PER PATIENT
# ============================================================

print("\n======================================")
print("LOGISTIC TREND TEST - ONE ECG/PATIENT")
print("======================================")

patient_data = (
    data.sort_values("ecg_id")
    .drop_duplicates(
        subset="patient_id",
        keep="first"
    )
    .copy()
)

patient_data["RR_quartile"] = pd.qcut(
    patient_data["RR_Mean_Global"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)

patient_data["RR_quartile_order"] = (
    patient_data["RR_quartile"]
    .map({"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4})
    .astype(float)
)

print("\nPatient-level records:", len(patient_data))

print("\nMissing P_Morph by RR quartile:")
print(
    patient_data.groupby(
        "RR_quartile",
        observed=False
    )["P_Morph_missing"].agg(
        ["count", "mean"]
    )
)

logit_formula = (
    "P_Morph_missing ~ RR_quartile_order "
    "+ age_z + age_ge90 + sex "
    "+ NORM + MI + STTC + CD + HYP"
)

logit_model = sm.Logit.from_formula(
    logit_formula,
    data=patient_data
)

logit_result = logit_model.fit(
    method="newton",
    maxiter=200,
    disp=True
)

print("\nLOGISTIC MODEL SUMMARY")
print(logit_result.summary())

results.append(
    extract_result(
        "Logistic_one_ECG_per_patient",
        logit_result
    )
)


# ============================================================
# 8. SAVE AND DISPLAY RESULTS
# ============================================================

results_df = pd.DataFrame(results)

output_file = OUTPUT_DIR / "rr_quartile_trend_test.csv"

results_df.to_csv(output_file, index=False)

print("\n======================================")
print("FINAL TREND TEST RESULTS")
print("======================================")

print(results_df.round(6).to_string(index=False))

print("\nInterpretation:")
print("OR < 1: odds of missing P_Morph decrease")
print("        as RR quartile increases from Q1 to Q4.")
print("OR > 1: odds increase as RR quartile increases.")
print("OR = 1: no linear trend on the log-odds scale.")

print("\nSaved:", output_file)
print("=== COMPLETED ===")
