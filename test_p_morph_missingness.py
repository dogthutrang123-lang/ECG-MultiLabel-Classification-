
import ast
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

BASE = "data"
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

# 1. Load data
db = pd.read_csv(f"{BASE}/ptbxl_database.csv")
scp = pd.read_csv(f"{BASE}/scp_statements.csv", index_col=0)
features = pd.read_csv(f"{BASE}/ptbxl_plus/ecgdeli_features.csv")

# 2. Build diagnostic labels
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

# 3. Merge and filter target records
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

# 4. Missingness indicator
# All 12 P_Morph columns were found to have
# identical missingness in the previous audit.
target["P_Morph_missing"] = (
    target["P_Morph_I"].isna().astype(int)
)

# 5. Test function
def run_tests(data, level):
    rows = []

    for label in LABELS:
        # Rows: label absent/present
        # Columns: P_Morph available/missing
        table = pd.crosstab(
            data[label],
            data["P_Morph_missing"]
        ).reindex(
            index=[0, 1],
            columns=[0, 1],
            fill_value=0
        )

        a = int(table.loc[1, 0])  # label+, available
        b = int(table.loc[1, 1])  # label+, missing
        c = int(table.loc[0, 0])  # label-, available
        d = int(table.loc[0, 1])  # label-, missing

        chi2, p, dof, expected = chi2_contingency(
            table,
            correction=False
        )

        # OR: odds of missing in label+ vs label-
        odds_ratio = (b * c) / (a * d)

        # Wald 95% CI for OR
        se = np.sqrt(
            1/a + 1/b + 1/c + 1/d
        )

        log_or = np.log(odds_ratio)

        ci_low = np.exp(log_or - 1.96 * se)
        ci_high = np.exp(log_or + 1.96 * se)

        rows.append({
            "level": level,
            "label": label,
            "label_positive_n": a + b,
            "label_positive_missing_pct": b / (a+b) * 100,
            "label_negative_missing_pct": d / (c+d) * 100,
            "odds_ratio": odds_ratio,
            "OR_CI_low": ci_low,
            "OR_CI_high": ci_high,
            "chi2": chi2,
            "p_value": p,
            "min_expected": expected.min()
        })

    result = pd.DataFrame(rows)

    result["q_value"] = multipletests(
        result["p_value"],
        method="fdr_bh"
    )[1]

    return result

# 6. Record-level analysis
record_results = run_tests(target, "record")

print("\n=== RECORD-LEVEL RESULTS ===")
print(record_results.to_string(index=False))

# 7. Patient-level sensitivity
# Select one deterministic ECG per patient:
# the record with the smallest ecg_id.
patient_data = (
    target.sort_values("ecg_id")
    .drop_duplicates("patient_id", keep="first")
    .copy()
)

assert len(patient_data) == 18617

patient_results = run_tests(
    patient_data,
    "one_record_per_patient"
)

print("\n=== PATIENT-LEVEL SENSITIVITY ===")
print(patient_results.to_string(index=False))

# 8. Save outputs
record_results.to_csv(
    "p_morph_missingness_record_tests.csv",
    index=False,
    encoding="utf-8-sig"
)

patient_results.to_csv(
    "p_morph_missingness_patient_tests.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved:")
print("- p_morph_missingness_record_tests.csv")
print("- p_morph_missingness_patient_tests.csv")
print("\n=== COMPLETED ===")
