
import pandas as pd
import numpy as np
import neurokit2 as nk

from pathlib import Path

from src.data import build_table, DIAGNOSTIC_LABELS
from src.models import (
    _split_data,
    read_ecg,
    preprocess_ecg,
    FILTER_CONFIG,
)

# 1. Load PTB-XL metadata
db = pd.read_csv(
    "data/ptbxl_database.csv",
    index_col="ecg_id"
)

scp = pd.read_csv(
    "data/scp_statements.csv",
    index_col=0
)

df = build_table(db, scp, mode="diagnostic")

# 2. Official patient-level split
train, val, test, _ = _split_data(
    df,
    DIAGNOSTIC_LABELS,
    None
)

# 3. Test 30 training records
root = Path("data")

counts = []
rr_means = []
failures = 0

for i in range(min(30, len(train))):
    try:
        x, fs = read_ecg(
            train.iloc[i],
            root,
            100
        )

        x = preprocess_ecg(
            x,
            fs,
            FILTER_CONFIG
        )

        # Lead II
        signal = x[:, 1]

        cleaned = nk.ecg_clean(
            signal,
            sampling_rate=fs,
            method="neurokit"
        )

        _, info = nk.ecg_peaks(
            cleaned,
            sampling_rate=fs,
            method="neurokit"
        )

        peaks = np.asarray(
            info["ECG_R_Peaks"],
            dtype=int
        )

        rr = np.diff(peaks) / fs

        counts.append(len(peaks))

        rr_means.append(
            float(np.mean(rr)) if len(rr) else np.nan
        )

    except Exception as e:
        failures += 1
        print(f"Record {i} failed: {e}")

# 4. Report
print("\n===== R-PEAK VALIDATION =====")

print("RECORDS TESTED:", min(30, len(train)))
print("SUCCESS:", len(counts))
print("FAILURES:", failures)

if counts:
    print(
        "R-PEAK COUNT MIN/MAX/MEAN:",
        np.min(counts),
        np.max(counts),
        round(float(np.mean(counts)), 2)
    )

    print(
        "RR MEAN MIN/MAX:",
        round(float(np.nanmin(rr_means)), 3),
        round(float(np.nanmax(rr_means)), 3)
    )

    print(
        "RR MEAN OF RECORDS:",
        round(float(np.nanmean(rr_means)), 3)
    )
