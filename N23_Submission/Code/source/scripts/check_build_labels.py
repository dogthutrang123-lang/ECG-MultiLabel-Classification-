
import pandas as pd
import numpy as np
import ast
from pathlib import Path

DATA = Path("data")

db = pd.read_csv(DATA / "ptbxl_database.csv")
scp = pd.read_csv(DATA / "scp_statements.csv")

DIAGNOSTIC_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

RHYTHM_LABELS = [
    "SR", "AFIB", "STACH", "SARRH",
    "SBRAD", "PACE", "SVARR", "BIGU",
    "AFLT", "SVTAC", "PSVT", "TRIGU"
]

scp = scp.set_index("Unnamed: 0")

diagnostic_map = scp[
    (scp["diagnostic"] == 1) &
    (scp["diagnostic_class"].isin(DIAGNOSTIC_LABELS))
]["diagnostic_class"].to_dict()

rhythm_map = scp[
    scp["rhythm"] == 1
]["rhythm"].to_dict()

def parse_codes(value):
    if pd.isna(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return {}

parsed_codes = db["scp_codes"].apply(parse_codes)

Y_diagnostic = np.zeros(
    (len(db), len(DIAGNOSTIC_LABELS)), dtype=np.int8
)

Y_rhythm = np.zeros(
    (len(db), len(RHYTHM_LABELS)), dtype=np.int8
)

diagnostic_index = {
    label: i for i, label in enumerate(DIAGNOSTIC_LABELS)
}

rhythm_index = {
    label: i for i, label in enumerate(RHYTHM_LABELS)
}

for row_idx, codes in enumerate(parsed_codes):
    for code in codes.keys():

        if code in diagnostic_map:
            label = diagnostic_map[code]
            Y_diagnostic[
                row_idx, diagnostic_index[label]
            ] = 1

        if code in rhythm_map:
            Y_rhythm[
                row_idx, rhythm_index[code]
            ] = 1

print("\n========== DIAGNOSTIC MATRIX ==========")
print("Shape:", Y_diagnostic.shape)
print("Labels:", DIAGNOSTIC_LABELS)

for i, label in enumerate(DIAGNOSTIC_LABELS):
    print(f"{label}: {Y_diagnostic[:, i].sum()}")

print("\n========== RHYTHM MATRIX ==========")
print("Shape:", Y_rhythm.shape)
print("Labels:", RHYTHM_LABELS)

for i, label in enumerate(RHYTHM_LABELS):
    print(f"{label}: {Y_rhythm[:, i].sum()}")

print("\n========== SAMPLE DISTRIBUTION ==========")
print("Total records:", len(db))
print("Diagnostic positive:",
      np.sum(Y_diagnostic.sum(axis=1) > 0))
print("Diagnostic no-label:",
      np.sum(Y_diagnostic.sum(axis=1) == 0))
print("Rhythm positive:",
      np.sum(Y_rhythm.sum(axis=1) > 0))
print("Rhythm no-label:",
      np.sum(Y_rhythm.sum(axis=1) == 0))

print("\n========== FOLD DISTRIBUTION ==========")

for fold in range(1, 11):
    mask = db["strat_fold"] == fold
    print(
        f"Fold {fold}: "
        f"Total={mask.sum()}, "
        f"Diagnostic={(Y_diagnostic[mask] > 0).any(axis=1).sum()}, "
        f"Rhythm={(Y_rhythm[mask] > 0).any(axis=1).sum()}"
    )

print("\n========== VALIDATION ==========")
print("Diagnostic binary:",
      np.isin(Y_diagnostic, [0, 1]).all())
print("Rhythm binary:",
      np.isin(Y_rhythm, [0, 1]).all())
print("Diagnostic labels:", Y_diagnostic.shape[1])
print("Rhythm labels:", Y_rhythm.shape[1])

print("\nLABEL MATRIX CHECK COMPLETED")

