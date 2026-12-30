
import numpy as np
from pathlib import Path

from src.data import load_metadata, read_ecg
from src.features import extract_features
from src.models import (
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    validate_feature_schema,
)

# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"

# ============================================================
# 2. LOAD METADATA
# ============================================================

db, scp = load_metadata(DATA_ROOT)

if db.empty:
    raise ValueError("PTB-XL metadata is empty.")

# Select one real ECG record
row = db.iloc[0]

# ============================================================
# 3. VALIDATE FEATURE SCHEMAS
# ============================================================

names_v1 = validate_feature_schema(FEATURE_VERSION_V1)
names_v2 = validate_feature_schema(FEATURE_VERSION_V2)

assert len(names_v1) == 111
assert len(names_v2) == 99

# ============================================================
# 4. TEST SAMPLING FREQUENCIES
# ============================================================

sampling_rates = [100, 500]

print("=" * 60)
print("RANDOM FOREST FEATURE VERSION TEST")
print("=" * 60)

for target_fs in sampling_rates:

    print(f"\nTesting sampling frequency: {target_fs} Hz")

    # Read real ECG
    x, fs = read_ecg(
        row,
        DATA_ROOT,
        fs=target_fs
    )

    if int(fs) != target_fs:
        raise ValueError(
            f"Expected {target_fs} Hz, received {fs} Hz."
        )

    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError(
            f"Invalid ECG shape: {x.shape}"
        )

    if not np.isfinite(x).all():
        raise ValueError("Raw ECG contains NaN or Inf.")

    # Extract V1
    features_v1 = extract_features(
        x,
        fs,
        feature_version="v1"
    )

    # Extract V2
    features_v2 = extract_features(
        x,
        fs,
        feature_version="v2"
    )

    features_v1 = np.asarray(
        features_v1,
        dtype=np.float32
    ).reshape(-1)

    features_v2 = np.asarray(
        features_v2,
        dtype=np.float32
    ).reshape(-1)

    # Validate dimensions
    assert features_v1.shape == (111,), (
        f"V1 shape error at {target_fs} Hz: "
        f"{features_v1.shape}"
    )

    assert features_v2.shape == (99,), (
        f"V2 shape error at {target_fs} Hz: "
        f"{features_v2.shape}"
    )

    # Validate finite values
    assert np.isfinite(features_v1).all(), (
        f"V1 contains NaN or Inf at {target_fs} Hz."
    )

    assert np.isfinite(features_v2).all(), (
        f"V2 contains NaN or Inf at {target_fs} Hz."
    )

    # Print results
    print("Sampling frequency:", fs)
    print("ECG shape:", x.shape)

    print("V1 shape:", features_v1.shape)
    print("V2 shape:", features_v2.shape)

    print("V1 finite:", np.isfinite(features_v1).all())
    print("V2 finite:", np.isfinite(features_v2).all())

    print("V1 schema:", len(names_v1))
    print("V2 schema:", len(names_v2))

    print(f"TEST {target_fs} Hz: PASSED")

# ============================================================
# 5. FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("FEATURE VERSION TEST: PASSED")
print("V1: 111 features")
print("V2: 99 features")
print("Sampling frequencies: 100 Hz and 500 Hz")
print("=" * 60)
