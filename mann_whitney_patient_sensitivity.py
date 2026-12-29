
import pandas as pd
import numpy as np
import ast

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# ==========================================
# 1. LOAD DATA
# ==========================================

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

original = pd.read_csv(
    "mann_whitney_global_results.csv"
)

labels = ["NORM", "MI", "STTC", "CD", "HYP"]

features = [
    "PQ_Int_Global",
    "PR_Int_Global",
    "P_Dur_Global",
    "QRS_Dur_Global",
    "QT_IntFramingham_Global",
    "QT_Int_Global",
    "RR_Mean_Global",
    "T_Dur_Global"
]

# ==========================================
# 2. BUILD DIAGNOSTIC LABELS
# ==========================================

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

# ==========================================
# 3. MERGE AND FILTER
# ==========================================

f = d[["ecg_id", "patient_id"]].join(y)

f = f.merge(
    e,
    on="ecg_id",
    validate="one_to_one"
)

f = f[f[labels].any(axis=1)].copy()

# ==========================================
# 4. KEEP ONE ECG PER PATIENT
# ==========================================

f = (
    f.sort_values("ecg_id")
     .drop_duplicates("patient_id", keep="first")
     .copy()
)

print("=== PATIENT-LEVEL DATA ===")
print("Total ECG:", len(f))
print("Unique patients:", f["patient_id"].nunique())

# ==========================================
# 5. MANN-WHITNEY U TEST
# ==========================================

rows = []

for label in labels:

    for feature in features:

        positive = f.loc[f[label], feature].dropna()
        negative = f.loc[~f[label], feature].dropna()

        result = mannwhitneyu(
            positive,
            negative,
            alternative="two-sided",
            method="asymptotic"
        )

        U = result.statistic

        rbc = (
            2 * U /
            (len(positive) * len(negative))
        ) - 1

        rows.append({
            "Label": label,
            "Feature": feature,
            "N_positive": len(positive),
            "N_negative": len(negative),
            "Median_positive": positive.median(),
            "IQR_positive": (
                positive.quantile(0.75) -
                positive.quantile(0.25)
            ),
            "Median_negative": negative.median(),
            "IQR_negative": (
                negative.quantile(0.75) -
                negative.quantile(0.25)
            ),
            "U": U,
            "p_value_patient": result.pvalue,
            "RBC_patient": rbc
        })

patient = pd.DataFrame(rows)

patient["q_value_patient"] = multipletests(
    patient["p_value_patient"],
    method="fdr_bh"
)[1]

patient["Significant_patient_FDR"] = (
    patient["q_value_patient"] < 0.05
)

# ==========================================
# 6. COMPARE WITH FULL ECG RESULTS
# ==========================================

comparison = original.merge(
    patient,
    on=["Label", "Feature"],
    suffixes=("_full", "_patient"),
    validate="one_to_one"
)

comparison["RBC_change"] = (
    comparison["RBC_patient"] -
    comparison["Rank_biserial"]
)

comparison["Absolute_RBC_change"] = (
    comparison["RBC_change"].abs()
)

comparison["Same_RBC_direction"] = (
    np.sign(comparison["RBC_patient"]) ==
    np.sign(comparison["Rank_biserial"])
)

comparison["Same_FDR_conclusion"] = (
    comparison["Significant_FDR"] ==
    comparison["Significant_patient_FDR"]
)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

patient.to_csv(
    "mann_whitney_patient_sensitivity_results.csv",
    index=False
)

comparison.to_csv(
    "mann_whitney_sensitivity_comparison.csv",
    index=False
)

# ==========================================
# 8. SUMMARY
# ==========================================

print("\n=== PATIENT-LEVEL MANN-WHITNEY RESULTS ===")

print(
    patient[
        [
            "Label",
            "Feature",
            "N_positive",
            "N_negative",
            "RBC_patient",
            "p_value_patient",
            "q_value_patient",
            "Significant_patient_FDR"
        ]
    ].round(6).to_string(index=False)
)

print("\n=== COMPARISON WITH FULL ECG ANALYSIS ===")

print(
    "Same RBC direction:",
    comparison["Same_RBC_direction"].sum(),
    "/40"
)

print(
    "Same FDR conclusion:",
    comparison["Same_FDR_conclusion"].sum(),
    "/40"
)

print(
    "Significant after patient-level FDR:",
    patient["Significant_patient_FDR"].sum(),
    "/40"
)

print(
    "Mean absolute RBC change:",
    round(comparison["Absolute_RBC_change"].mean(), 6)
)

print(
    "Maximum absolute RBC change:",
    round(comparison["Absolute_RBC_change"].max(), 6)
)

print("\nSaved:")
print("- mann_whitney_patient_sensitivity_results.csv")
print("- mann_whitney_sensitivity_comparison.csv")
