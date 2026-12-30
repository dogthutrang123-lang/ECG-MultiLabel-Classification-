from pathlib import Path
import numpy as np

from src.data import load_metadata, build_table, split_table, read_ecg
from src.models import (
    FILTER_CONFIG,
    preprocess_ecg,
    _extract_feature_matrix
)
from src.features import extract_features

root = Path("data")

db, scp = load_metadata(root)
df = build_table(db, scp, mode="diagnostic")

splits = split_table(df)
sample = splits["train"].head(100)

print("Testing records:", len(sample))

for version in ("v1", "v2"):
    print(f"\nTesting Feature {version.upper()}")

    cached_features = _extract_feature_matrix(
        sample,
        root,
        100,
        FILTER_CONFIG,
        feature_version=(
            "ecg_12lead_9features_plus_rhythm_v3"
            if version == "v1"
            else "ecg_12lead_8features_plus_rhythm_v1"
        )
    )

    direct_features = []

    for _, row in sample.iterrows():
        x, fs = read_ecg(row, root, 100)
        x = preprocess_ecg(x, fs, FILTER_CONFIG)

        feat = extract_features(
            x,
            fs,
            feature_version=version
        )
        direct_features.append(feat)

    direct_features = np.stack(direct_features)

    difference = np.abs(cached_features - direct_features)

    print("Cached shape:", cached_features.shape)
    print("Direct shape:", direct_features.shape)
    print("Maximum absolute difference:", difference.max())
    print("Mean absolute difference:", difference.mean())

    assert np.allclose(
        cached_features,
        direct_features,
        rtol=1e-5,
        atol=1e-6
    )

    print("PASS")

print("\nRF CACHE CONSISTENCY TEST PASSED")
