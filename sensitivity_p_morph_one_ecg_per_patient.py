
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


# 1. Load data
features = pd.read_csv(FEATURE_FILE)
metadata = pd.read_csv(META_FILE)
scp = pd.read_csv(SCP_FILE)

scp = scp.rename(columns={"Unnamed: 0": "scp_code"})

if "scp_code" not in scp.columns:
    raise ValueError("Missing scp_code in SCP statements.")

scp["diagnostic"] = scp["diagnostic"].fillna(0).astype(int)

diagnostic_map = (
    scp.loc[
        scp["diagnostic"] == 1,
        ["scp_code", "diagnostic_class"]
    ]
    .drop_duplicates("scp_code")
)

target_labels = ["NORM", "MI", "STTC", "CD", "HYP"]

code_to_class = dict(
    zip(
        diagnostic_map["scp_code"],
        diagnostic_map["diagnostic_class"]
    )
)


# 2. Build diagnostic labels
def get_target_labels(code_string):
    try:
        codes = ast.literal_eval(code_string)
    except (ValueError, SyntaxError, TypeError):
        codes = {}

    result = {label: 0 for label in target_labels}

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
    metadata[target_labels].sum(axis=1) > 0
].copy()


# 3. Merge
data = metadata.merge(
    features,
    on="ecg_id",
    how="inner",
    validate="one_to_one"
)

print("Original target records:", len(data))
print("Original unique patients:", data["patient_id"].nunique())


# 4. Select one ECG per patient
data = (
    data.sort_values("ecg_id")
    .drop_duplicates(subset="patient_id", keep="first")
    .copy()
)

print("\nONE ECG PER PATIENT")
print("Records:", len(data))
print("Unique patients:", data["patient_id"].nunique())


# 5. Define variables
data["P_Morph_missing"] = data["P_Morph_I"].isna().astype(int)

data["age_ge90"] = (data["age"] >= 300).astype(int)
data["age_model"] = data["age"].where(data["age"] < 300, 90)

data["age_z"] = (
    data["age_model"] - data["age_model"].mean()
) / data["age_model"].std()

data["RR_z"] = (
    data["RR_Mean_Global"] - data["RR_Mean_Global"].mean()
) / data["RR_Mean_Global"].std()

model_columns = [
    "P_Morph_missing",
    "NORM", "MI", "STTC", "CD", "HYP",
    "age_z", "age_ge90", "sex", "RR_z"
]

model_data = data[model_columns].dropna().copy()

print("\nModel observations:", len(model_data))


# 6. Logistic regression
formula = (
    "P_Morph_missing ~ NORM + MI + STTC + CD + HYP "
    "+ age_z + age_ge90 + sex + RR_z"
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

print("\n=== ONE-ECG-PER-PATIENT LOGISTIC REGRESSION ===")
print(result.summary())


# 7. Extract results
terms = [
    "NORM", "MI", "STTC", "CD", "HYP",
    "age_z", "age_ge90", "sex", "RR_z"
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

label_mask = results_df["variable"].isin(target_labels)
results_df["q_value"] = np.nan

results_df.loc[label_mask, "q_value"] = multipletests(
    results_df.loc[label_mask, "p_value"],
    method="fdr_bh"
)[1]


# 8. Save
output_file = (
    OUTPUT_DIR / "sensitivity_one_ecg_per_patient.csv"
)

results_df.to_csv(output_file, index=False)

print("\n=== SENSITIVITY RESULTS ===")
print(results_df.round(6).to_string(index=False))

print("\nSaved:", output_file)
print("=== COMPLETED ===")
