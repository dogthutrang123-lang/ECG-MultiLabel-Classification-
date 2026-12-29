
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import read_ecg
from src.models import (
    preprocess_ecg,
    FILTER_CONFIG,
    N_FEATURES,
    FEATURE_VERSION,
    _validate_feature_schema,
)
from src.features import extract_features


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
METADATA_PATH = DATA_ROOT / "ptbxl_database.csv"

FS = 100
SAMPLE_SIZE = 200
RANDOM_SEED = 42

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "feature_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD METADATA AND VALIDATE
# =========================================================

print("=" * 65)
print("RANDOM FOREST FEATURE QUALITY CHECK")
print("=" * 65)

if not METADATA_PATH.is_file():
    raise FileNotFoundError(METADATA_PATH)

df = pd.read_csv(METADATA_PATH)

required_columns = ["strat_fold", "filename_lr"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

feature_names = _validate_feature_schema()

assert len(feature_names) == N_FEATURES

print("Total records:", len(df))
print("Feature version:", FEATURE_VERSION)
print("Number of features:", N_FEATURES)
print("Sampling frequency:", FS)


# =========================================================
# 3. SELECT TRAIN RECORDS ONLY
# =========================================================

train_df = df[df["strat_fold"].isin(range(1, 9))].copy()

if train_df.empty:
    raise ValueError("Training partition is empty.")

available_df = train_df[
    train_df["filename_lr"].notna()
].copy()

sample_size = min(SAMPLE_SIZE, len(available_df))

sample_df = available_df.sample(
    n=sample_size,
    random_state=RANDOM_SEED
).reset_index(drop=True)

print("\nTRAIN DATA")
print("Train records:", len(train_df))
print("Selected records:", len(sample_df))
print("Selected folds:", sorted(sample_df["strat_fold"].unique()))


# =========================================================
# 4. EXTRACT FEATURE MATRIX
# =========================================================

feature_rows = []

for i, (_, row) in enumerate(sample_df.iterrows()):

    try:
        # Read ECG
        x, actual_fs = read_ecg(
            row,
            DATA_ROOT,
            FS
        )

        if int(actual_fs) != FS:
            raise ValueError("Unexpected sampling frequency.")

        # Preprocess ECG
        filtered = preprocess_ecg(
            x,
            FS,
            FILTER_CONFIG
        )

        # Extract features
        features = np.asarray(
            extract_features(filtered, FS),
            dtype=np.float32
        ).reshape(-1)

        if features.shape != (N_FEATURES,):
            raise ValueError(
                f"Invalid feature shape: {features.shape}"
            )

        if not np.isfinite(features).all():
            raise ValueError("Features contain NaN or Inf.")

        feature_rows.append(features)

        if (i + 1) % 20 == 0:
            print(f"Processed: {i + 1}/{sample_size}")

    except Exception as exc:
        raise RuntimeError(
            f"Failed at sampled record {i}, "
            f"record path={row['filename_lr']}: {exc}"
        ) from exc


# =========================================================
# 5. BUILD FEATURE MATRIX
# =========================================================

X = np.vstack(feature_rows).astype(
    np.float32,
    copy=False
)

print("\nFEATURE MATRIX")
print("Shape:", X.shape)
print("Expected columns:", N_FEATURES)
print("All finite:", np.isfinite(X).all())

assert X.shape == (sample_size, N_FEATURES)
assert np.isfinite(X).all()


# =========================================================
# 6. FEATURE STATISTICS
# =========================================================

feature_df = pd.DataFrame(
    X,
    columns=feature_names
)

stats = pd.DataFrame({
    "feature": feature_names,
    "mean": feature_df.mean().values,
    "std": feature_df.std(ddof=0).values,
    "minimum": feature_df.min().values,
    "maximum": feature_df.max().values,
    "median": feature_df.median().values,
    "missing_count": feature_df.isna().sum().values,
})

stats["zero_variance"] = stats["std"] == 0

# IQR-based outlier counts
q1 = feature_df.quantile(0.25)
q3 = feature_df.quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outlier_counts = (
    (feature_df.lt(lower) | feature_df.gt(upper))
    .sum()
)

stats["iqr_outlier_count"] = outlier_counts.values
stats["iqr_outlier_ratio"] = (
    stats["iqr_outlier_count"] / len(feature_df)
)


# =========================================================
# 7. QUALITY SUMMARY
# =========================================================

zero_variance_features = stats[
    stats["zero_variance"]
]

high_outlier_features = stats[
    stats["iqr_outlier_ratio"] > 0.10
]

print("\n" + "=" * 65)
print("FEATURE QUALITY SUMMARY")
print("=" * 65)

print("Number of records:", len(feature_df))
print("Number of features:", len(feature_names))
print("NaN values:", int(feature_df.isna().sum().sum()))
print("Inf values:", int(np.isinf(X).sum()))
print("Zero variance features:", len(zero_variance_features))
print("Features with >10% IQR outliers:", len(high_outlier_features))

print("\nZERO VARIANCE FEATURES")

if zero_variance_features.empty:
    print("None")
else:
    print(zero_variance_features["feature"].to_string(index=False))

print("\nHIGH OUTLIER FEATURES")

if high_outlier_features.empty:
    print("None")
else:
    print(
        high_outlier_features[
            ["feature", "iqr_outlier_ratio"]
        ].to_string(index=False)
    )


# =========================================================
# 8. SAVE RESULTS
# =========================================================

matrix_path = OUTPUT_DIR / "rf_feature_matrix_sample.csv"
stats_path = OUTPUT_DIR / "rf_feature_statistics.csv"
correlation_path = OUTPUT_DIR / "rf_feature_correlation.csv"

feature_df.to_csv(matrix_path, index=False)
stats.to_csv(stats_path, index=False)

feature_df.corr().to_csv(correlation_path)

print("\nSAVED FILES")
print(matrix_path)
print(stats_path)
print(correlation_path)


# =========================================================
# 9. FINAL CHECK
# =========================================================

print("\n" + "=" * 65)
print("FINAL RESULT")
print("=" * 65)

if (
    np.isfinite(X).all()
    and len(zero_variance_features) == 0
):
    print("FEATURE MATRIX BASIC QUALITY CHECK: PASSED")
else:
    print("FEATURE MATRIX NEEDS FURTHER REVIEW")

print("Feature version:", FEATURE_VERSION)
print("Feature count:", N_FEATURES)
print("=" * 65)
