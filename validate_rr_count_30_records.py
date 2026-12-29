
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

SIGNAL_DIR = ROOT / "data" / "ptb-xl" / "records100"
FEATURE_FILE = ROOT / "data" / "ptbxl_plus" / "ecgdeli_features.csv"

RR_COL = "RR_Mean_Global"
COUNT_COL = "P_Morph_I_count"
MORPH_COL = "P_Morph_I"

# 1. Load ECGDeli features
features = pd.read_csv(FEATURE_FILE)

# 2. Read the 30 actual signal headers
rows = []

for header in SIGNAL_DIR.rglob("*.hea"):
    with open(header, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()

    parts = first_line.split()

    if len(parts) < 4:
        continue

    record_name = parts[0]
    sampling_rate = float(parts[2])
    samples = int(parts[3])

    ecg_id = int(record_name.split("_")[0])

    rows.append({
        "ecg_id": ecg_id,
        "sampling_rate": sampling_rate,
        "samples": samples,
        "duration_seconds": samples / sampling_rate
    })

signals = pd.DataFrame(rows)

# 3. Match exact ecg_id
matched = signals.merge(
    features[["ecg_id", RR_COL, COUNT_COL, MORPH_COL]],
    on="ecg_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

matched["RR_Count_Product"] = (
    matched[RR_COL] * matched[COUNT_COL]
)

matched["product_minus_duration_ms"] = (
    matched["RR_Count_Product"]
    - matched["duration_seconds"] * 1000
)

print("\n=== MATCHING AUDIT ===")
print("Signal records:", len(signals))
print("Matched ECGDeli records:", (matched["_merge"] == "both").sum())
print("Unmatched records:", (matched["_merge"] != "both").sum())

print("\n=== RECORD-LEVEL COMPARISON ===")
print(
    matched[
        [
            "ecg_id",
            "sampling_rate",
            "samples",
            "duration_seconds",
            RR_COL,
            COUNT_COL,
            MORPH_COL,
            "RR_Count_Product",
            "product_minus_duration_ms"
        ]
    ].round(3).to_string(index=False)
)

valid = matched.loc[
    matched["_merge"].eq("both")
    & matched[MORPH_COL].notna()
    & matched[COUNT_COL].gt(0)
].copy()

print("\n=== VALID P_MORPH RECORDS ===")
print("N:", len(valid))

if len(valid):
    print("\nRR x Count summary:")
    print(valid["RR_Count_Product"].describe().round(3))

    print("\nDifference from actual duration (ms):")
    print(valid["product_minus_duration_ms"].describe().round(3))

    print("\nMean absolute difference (ms):")
    print(
        valid["product_minus_duration_ms"]
        .abs()
        .mean()
    )

output = (
    ROOT / "results" / "p_morph_missingness"
    / "validate_rr_count_30_records.csv"
)

matched.to_csv(output, index=False)

print("\nSaved:", output)
print("=== COMPLETED ===")
