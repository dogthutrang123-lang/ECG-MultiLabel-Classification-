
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
# 3. MERGE ECGDELI FEATURES
# ==========================================

f = d[["ecg_id", "patient_id"]].join(y)

f = f.merge(
    e,
    on="ecg_id",
    validate="one_to_one"
)

# Keep ECGs with at least one target label
f = f[f[labels].any(axis=1)].copy()

print("Total ECG:", len(f))
print("Unique patients:", f["patient_id"].nunique())

# ==========================================
# 4. MANN-WHITNEY U TEST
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

        # Rank-biserial correlation
        rbc = 2 * U / (
            len(positive) * len(negative)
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
            "p_value": result.pvalue,
            "Rank_biserial": rbc
        })

# ==========================================
# 5. BH-FDR CORRECTION
# ==========================================

out = pd.DataFrame(rows)

out["q_value_BH"] = multipletests(
    out["p_value"],
    method="fdr_bh"
)[1]

out["Significant_FDR"] = out["q_value_BH"] < 0.05

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n=== MANN-WHITNEY U: 8 GLOBAL FEATURES ===")

print(
    out.round(6).to_string(index=False)
)

print(
    "\nSignificant before FDR:",
    (out["p_value"] < 0.05).sum(),
    "/40"
)

print(
    "Significant after BH-FDR:",
    out["Significant_FDR"].sum(),
    "/40"
)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

out.to_csv(
    "mann_whitney_global_results.csv",
    index=False
)

print("\nSaved: mann_whitney_global_results.csv")
