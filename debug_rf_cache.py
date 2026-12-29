from pathlib import Path
import numpy as np
import pandas as pd

from src.data import load_metadata, build_table, split_table, read_ecg
from src.models import (
    FILTER_CONFIG,
    preprocess_ecg,
    _load_or_create_cached_ecg,
)
from src.features import extract_features, get_feature_names

root = Path("data")

db, scp = load_metadata(root)
df = build_table(db, scp, mode="diagnostic")
train = split_table(df)["train"].head(100)

for version in ("v1", "v2"):
    print(f"\n========== FEATURE {version.upper()} ==========")

    names = get_feature_names(version)

    for i, (_, row) in enumerate(train.iterrows()):
        x_direct, fs = read_ecg(row, root, 100)
        x_direct = preprocess_ecg(
            x_direct, fs, FILTER_CONFIG
        )

        x_cache = _load_or_create_cached_ecg(
            row, root, 100, FILTER_CONFIG
        )

        ecg_diff = np.abs(x_direct - x_cache)

        f_direct = extract_features(
            x_direct, fs, feature_version=version
        )

        f_cache = extract_features(
            x_cache, fs, feature_version=version
        )

        diff = np.abs(f_direct - f_cache)

        if diff.max() > 1e-6 or ecg_diff.max() > 1e-7:
            print(f"\nRecord index: {i}")
            print("ECG max difference:", ecg_diff.max())
            print("Feature max difference:", diff.max())

            indices = np.where(diff > 1e-6)[0]

            for j in indices:
                print(
                    names[j],
                    "| Direct:", f_direct[j],
                    "| Cache:", f_cache[j],
                    "| Difference:", diff[j]
                )

            if ecg_diff.max() > 1e-7:
                print("ECG arrays are not identical.")

            break
    else:
        print("No differences detected.")

print("\nDEBUG COMPLETED")
