
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_metadata, build_table, parse_codes
from src.models import _split_data, _target_matrix


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

DB_PATH = DATA / "ptbxl_database.csv"
SCP_PATH = DATA / "scp_statements.csv"

OUTPUT = ROOT / "artifacts" / "dataset_quality"
OUTPUT.mkdir(parents=True, exist_ok=True)

RHYTHM_LABELS = [
    "SR", "AFIB", "STACH", "SARRH",
    "SBRAD", "PACE", "SVARR", "BIGU",
    "AFLT", "SVTAC", "PSVT", "TRIGU",
]

SEED = 42


# =========================================================
# 2. LOAD DATA
# =========================================================

print("=" * 65)
print("PTB-XL RHYTHM DATASET QUALITY CHECK")
print("=" * 65)

for path in (DB_PATH, SCP_PATH):
    if not path.is_file():
        raise FileNotFoundError(path)

db = pd.read_csv(DB_PATH)
scp = pd.read_csv(SCP_PATH, index_col=0)
scp.index = scp.index.astype(str).str.strip()
print("Metadata records:", len(db))
print("Rhythm labels:", len(RHYTHM_LABELS))


# =========================================================
# 3. BUILD RHYTHM TABLE
# =========================================================

df = build_table(
    db,
    scp,
    mode="rhythm",
    labels=RHYTHM_LABELS,
)
df = build_table(
    db,
    scp,
    mode="rhythm",
    labels=RHYTHM_LABELS,
)

# ===== DEBUG BUILD_TABLE =====
print("\n" + "=" * 60)
print("DEBUG BUILD_TABLE")
print("=" * 60)

print("SCP index sample:", scp.index[:10].tolist())

rhythm_mask = (
    pd.to_numeric(scp["rhythm"], errors="coerce")
    .fillna(0) == 1
)

rhythm_codes = set(scp.index[rhythm_mask].astype(str))

print("\nRhythm codes:")
print(sorted(rhythm_codes))

print("\nRaw scp_codes:")
print(repr(db.iloc[0]["scp_codes"]))

parsed = parse_codes(db.iloc[0]["scp_codes"])

print("\nParsed scp_codes:")
print(repr(parsed))

present_codes = {str(code) for code in parsed}

print("\nIntersection:")
print(sorted(rhythm_codes.intersection(present_codes)))

print("\nSelected labels:")
print(RHYTHM_LABELS)

print("\nDataFrame shape:", None if df is None else df.shape)
# ===== END DEBUG =====

if df is None or df.empty:
    raise ValueError("Rhythm dataset is empty.")
if df is None or df.empty:
    raise ValueError("Rhythm dataset is empty.")

print("\nFILTERED RHYTHM DATASET")
print("Records:", len(df))


# =========================================================
# 4. PATIENT-LEVEL SPLIT
# =========================================================

train, val, test, train_full = _split_data(
    df,
    RHYTHM_LABELS,
    limit=None,
)

partitions = {
    "Train": train,
    "Validation": val,
    "Test": test,
}

print("\nPARTITION SUMMARY")

for name, frame in partitions.items():
    print(f"{name}: {len(frame)} records")

# Verify folds
for name, frame in partitions.items():
    if "strat_fold" not in frame.columns:
        raise ValueError("Missing strat_fold column.")

    folds = sorted(frame["strat_fold"].unique().tolist())
    print(f"{name} folds: {folds}")

    if name == "Train" and not set(folds).issubset(set(range(1, 9))):
        raise ValueError("Train contains an unexpected fold.")

    if name == "Validation" and folds != [9]:
        raise ValueError("Validation must use fold 9.")

    if name == "Test" and folds != [10]:
        raise ValueError("Test must use fold 10.")


# =========================================================
# 5. PATIENT OVERLAP CHECK
# =========================================================

if "patient_id" not in df.columns:
    raise ValueError("patient_id column is missing.")

patient_sets = {
    name: set(frame["patient_id"].dropna().tolist())
    for name, frame in partitions.items()
}

overlap_results = []

pairs = [
    ("Train", "Validation"),
    ("Train", "Test"),
    ("Validation", "Test"),
]

for a, b in pairs:
    overlap = patient_sets[a] & patient_sets[b]

    overlap_results.append({
        "partition_a": a,
        "partition_b": b,
        "overlapping_patients": len(overlap),
        "status": "PASS" if len(overlap) == 0 else "FAIL",
    })

overlap_df = pd.DataFrame(overlap_results)

print("\nPATIENT OVERLAP")
print(overlap_df.to_string(index=False))

if (overlap_df["overlapping_patients"] > 0).any():
    raise ValueError("Patient leakage detected!")


# =========================================================
# 6. LABEL DISTRIBUTION
# =========================================================

distribution = []

for name, frame in partitions.items():

    y = _target_matrix(frame, RHYTHM_LABELS)

    for j, label in enumerate(RHYTHM_LABELS):

        positive = int(y[:, j].sum())
        negative = int(len(y) - positive)

        distribution.append({
            "partition": name,
            "label": label,
            "total": len(y),
            "positive": positive,
            "negative": negative,
            "prevalence": positive / len(y),
        })

distribution_df = pd.DataFrame(distribution)

print("\nLABEL DISTRIBUTION")
print(
    distribution_df.to_string(
        index=False,
        formatters={"prevalence": "{:.4f}".format},
    )
)


# =========================================================
# 7. SINGLE-CLASS LABEL CHECK
# =========================================================

single_class = distribution_df[
    (distribution_df["positive"] == 0)
    | (distribution_df["negative"] == 0)
]

print("\nSINGLE-CLASS LABELS")

if single_class.empty:
    print("None")
else:
    print(single_class.to_string(index=False))


# =========================================================
# 8. LOAD FEATURE CORRELATION
# =========================================================

correlation_path = (
    ROOT
    / "artifacts"
    / "feature_quality"
    / "rf_feature_correlation.csv"
)

if correlation_path.is_file():

    corr = pd.read_csv(
        correlation_path,
        index_col=0,
    )

    corr = corr.apply(pd.to_numeric, errors="coerce")

    if corr.shape[0] != corr.shape[1]:
        raise ValueError("Correlation matrix is not square.")

    upper = corr.where(
        np.triu(
            np.ones(corr.shape, dtype=bool),
            k=1,
        )
    )

    high_corr = (
        upper.stack()
        .rename("correlation")
        .reset_index()
    )

    high_corr.columns = [
        "feature_1",
        "feature_2",
        "correlation",
    ]

    high_corr = high_corr[
        high_corr["correlation"].abs() >= 0.95
    ].copy()

    high_corr["absolute_correlation"] = (
        high_corr["correlation"].abs()
    )

    high_corr = high_corr.sort_values(
        "absolute_correlation",
        ascending=False,
    )

    print("\nHIGH CORRELATION PAIRS (|r| >= 0.95)")
    print("Number of pairs:", len(high_corr))

else:
    print("\nCorrelation file not found.")
    high_corr = pd.DataFrame()


# =========================================================
# 9. SAVE REPORTS
# =========================================================

distribution_path = OUTPUT / "rhythm_label_distribution.csv"
overlap_path = OUTPUT / "patient_overlap_check.csv"
correlation_output = OUTPUT / "high_correlation_features.csv"

distribution_df.to_csv(
    distribution_path,
    index=False,
)

overlap_df.to_csv(
    overlap_path,
    index=False,
)

high_corr.to_csv(
    correlation_output,
    index=False,
)


# =========================================================
# 10. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 65)
print("FINAL DATASET QUALITY SUMMARY")
print("=" * 65)

print("Rhythm records:", len(df))
print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))

print(
    "Patient leakage:",
    "NOT DETECTED"
    if (overlap_df["overlapping_patients"] == 0).all()
    else "DETECTED",
)

print("Label distribution report:", distribution_path)
print("Patient overlap report:", overlap_path)
print("Correlation report:", correlation_output)

print("\nDATASET QUALITY CHECK COMPLETED")
print("=" * 65)
