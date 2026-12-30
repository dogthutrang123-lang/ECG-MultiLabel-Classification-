
from pathlib import Path
import numpy as np

from src.data import load_metadata, read_ecg
from src.models import preprocess_ecg, FILTER_CONFIG, N_FEATURES
from src.features import extract_features

ROOT = Path("data")
SAMPLE_RATE = 100

df, _ = load_metadata(ROOT)

print("=" * 60)
print("FULL ECG FEATURE VALIDATION")
print("=" * 60)
print("TOTAL RECORDS:", len(df))
print("EXPECTED FEATURES:", N_FEATURES)

success = 0
failures = []

for i, (_, row) in enumerate(df.iterrows()):
    try:
        x, fs = read_ecg(row, ROOT, SAMPLE_RATE)
        x = preprocess_ecg(x, int(fs), FILTER_CONFIG)

        features = np.asarray(
            extract_features(x, int(fs)),
            dtype=np.float32
        ).reshape(-1)

        if features.shape != (N_FEATURES,):
            raise ValueError(
                f"Invalid feature shape: {features.shape}"
            )

        if not np.isfinite(features).all():
            raise ValueError("NaN or Inf detected")

        success += 1

    except Exception as e:
        failures.append({
            "index": i,
            "record": row.get("filename_lr", "unknown"),
            "error": str(e)
        })

    if (i + 1) % 1000 == 0:
        print(
            f"PROGRESS: {i+1}/{len(df)} "
            f"| SUCCESS: {success} "
            f"| FAILURES: {len(failures)}"
        )

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print("TOTAL:", len(df))
print("SUCCESS:", success)
print("FAILURES:", len(failures))

if failures:
    print("\nFIRST 20 FAILURES:")
    for item in failures[:20]:
        print(item)

print("\nVALIDATION COMPLETE")

