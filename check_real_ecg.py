
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import read_ecg
from src.models import (
    preprocess_ecg,
    N_FEATURES,
    FEATURE_VERSION,
    FILTER_CONFIG,
)
from src.features import extract_features


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"

METADATA_PATH = DATA_ROOT / "ptbxl_database.csv"

EXPECTED_LEADS = 12


# =========================================================
# 2. CHECK DATASET PATHS
# =========================================================

print("=" * 60)
print("PTB-XL REAL ECG PIPELINE TEST")
print("=" * 60)

if not METADATA_PATH.is_file():
    raise FileNotFoundError(
        f"Cannot find metadata file: {METADATA_PATH}"
    )

df = pd.read_csv(METADATA_PATH)

required_columns = ["filename_lr", "filename_hr"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing metadata column: {column}"
        )

print("Metadata:", METADATA_PATH)
print("Total records:", len(df))


# =========================================================
# 3. FIND A RECORD WITH BOTH 100 Hz AND 500 Hz FILES
# =========================================================

selected_row = None

for _, row in df.iterrows():

    path_100 = row["filename_lr"]
    path_500 = row["filename_hr"]

    if not isinstance(path_100, str) or not isinstance(path_500, str):
        continue

    file_100 = DATA_ROOT / path_100
    file_500 = DATA_ROOT / path_500

    header_100 = file_100.with_suffix(".hea")
    header_500 = file_500.with_suffix(".hea")

    if header_100.is_file() and header_500.is_file():
        selected_row = row
        break

if selected_row is None:
    raise FileNotFoundError(
        "No record with both 100 Hz and 500 Hz WFDB files was found. "
        "Please check the PTB-XL data directory."
    )

print("\nSelected ECG record:")
print("100 Hz:", selected_row["filename_lr"])
print("500 Hz:", selected_row["filename_hr"])


# =========================================================
# 4. TEST BOTH SAMPLING FREQUENCIES
# =========================================================

for fs in (100, 500):

    print("\n" + "=" * 60)
    print(f"TESTING ECG AT {fs} Hz")
    print("=" * 60)

    # -----------------------------------------------------
    # Step 1: Read ECG
    # -----------------------------------------------------

    x, actual_fs = read_ecg(
        selected_row,
        DATA_ROOT,
        fs
    )

    print("\n[1] ECG READING")
    print("Original shape:", x.shape)
    print("Sampling frequency:", actual_fs)
    print("Data type:", x.dtype)
    print("All finite:", np.isfinite(x).all())

    assert x.ndim == 2
    assert x.shape[1] == EXPECTED_LEADS
    assert actual_fs == fs
    assert np.isfinite(x).all()

    # -----------------------------------------------------
    # Step 2: Preprocessing
    # -----------------------------------------------------

    filtered = preprocess_ecg(
        x,
        fs,
        FILTER_CONFIG
    )

    print("\n[2] ECG PREPROCESSING")
    print("Filtered shape:", filtered.shape)
    print("All finite:", np.isfinite(filtered).all())

    assert filtered.shape == x.shape
    assert np.isfinite(filtered).all()

    # -----------------------------------------------------
    # Step 3: Feature extraction
    # -----------------------------------------------------

    features = np.asarray(
        extract_features(filtered, fs),
        dtype=np.float32
    ).reshape(-1)

    print("\n[3] FEATURE EXTRACTION")
    print("Feature shape:", features.shape)
    print("Feature count:", len(features))
    print("Expected features:", N_FEATURES)
    print("All finite:", np.isfinite(features).all())

    assert features.shape == (N_FEATURES,)
    assert np.isfinite(features).all()

    # -----------------------------------------------------
    # Step 4: Basic feature statistics
    # -----------------------------------------------------

    print("\n[4] FEATURE STATISTICS")
    print("Minimum:", float(features.min()))
    print("Maximum:", float(features.max()))
    print("Mean:", float(features.mean()))
    print("Standard deviation:", float(features.std()))

    print(f"\nRESULT {fs} Hz: PASSED")


# =========================================================
# 5. FINAL RESULT
# =========================================================

print("\n" + "=" * 60)
print("FINAL PIPELINE TEST")
print("=" * 60)

print("Feature version:", FEATURE_VERSION)
print("Expected feature count:", N_FEATURES)
print("100 Hz test: PASSED")
print("500 Hz test: PASSED")
print("REAL ECG PIPELINE TEST: PASSED")
print("=" * 60)
