
import ast
import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.stats.multitest import multipletests

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

# 1. Load data
db = pd.read_csv("data/ptbxl_database.csv")
scp = pd.read_csv("data/scp_statements.csv", index_col=0)
features = pd.read_csv("data/ptbxl_plus/ecgdeli_features.csv")

# 2. Build labels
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

# 3. Filter and merge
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

# 4. Outcome: P_Morph missingness
target["P_Morph_missing"] = (
    target["P_Morph_I"].isna().astype(int)
)

# 5. Age handling
target["age_ge90"] = (
    target["age"] >= 300
).astype(int)

target["age_model"] = target["age"].where(
    target["age"] < 300,
    90
)

# Standardize age for numerical stability
target["age_z"] = (
    target["age_model"] - target["age_model"].mean()
) / target["age_model"].std()

# Sex: PTB-XL coding 0=male, 1=female
target["sex"] = target["sex"].astype(int)

# 6. GEE model
formula = (
    "P_Morph_missing ~ "
    "NORM + MI + STTC + CD + HYP + "
    "age_z + age_ge90 + sex"
)

model = sm.GEE.from_formula(
    formula,
    groups="patient_id",
    data=target,
    family=Binomial(),
    cov_struct=Exchangeable()
)

result = model.fit()

print("\n=== GEE MODEL SUMMARY ===")
print(result.summary())

# 7. Extract label effects
rows = []

for label in LABELS:
    beta = result.params[label]
    se = result.bse[label]
    p = result.pvalues[label]

    rows.append({
        "label": label,
        "beta": beta,
        "OR": np.exp(beta),
        "CI_low": np.exp(beta - 1.96 * se),
        "CI_high": np.exp(beta + 1.96 * se),
        "p_value": p
    })

out = pd.DataFrame(rows)

out["q_value"] = multipletests(
    out["p_value"],
    method="fdr_bh"
)[1]

print("\n=== ADJUSTED GEE RESULTS ===")
print(out.to_string(index=False))

out.to_csv(
    "gee_p_morph_missingness_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: gee_p_morph_missingness_results.csv")
print("=== COMPLETED ===")
