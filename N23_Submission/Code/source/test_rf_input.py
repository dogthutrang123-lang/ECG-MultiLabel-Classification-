from pathlib import Path
import numpy as np

from src.data import load_metadata, build_table, split_table
from src.models import FILTER_CONFIG, _extract_feature_matrix
from src.features import get_feature_names

root = Path("data")
labels = ["NORM", "MI", "STTC", "CD", "HYP"]

db, scp = load_metadata(root)
df = build_table(db, scp, mode="diagnostic")
splits = split_table(df)

train = splits["train"]
val = splits["val"]

print("TRAIN RECORDS:", len(train))
print("VALIDATION RECORDS:", len(val))

for version in ("v1", "v2"):
    print(f"\n========== FEATURE {version.upper()} ==========")

    feature_version = (
        "ecg_12lead_9features_plus_rhythm_v3"
        if version == "v1"
        else "ecg_12lead_8features_plus_rhythm_v1"
    )

    names = get_feature_names(version)

    x_train = _extract_feature_matrix(
        train, root, 100, FILTER_CONFIG,
        feature_version=feature_version
    )

    x_val = _extract_feature_matrix(
        val, root, 100, FILTER_CONFIG,
        feature_version=feature_version
    )

    print("Train shape:", x_train.shape)
    print("Validation shape:", x_val.shape)
    print("Expected features:", len(names))

    print("Train contains NaN:", np.isnan(x_train).any())
    print("Train contains Inf:", np.isinf(x_train).any())
    print("Validation contains NaN:", np.isnan(x_val).any())
    print("Validation contains Inf:", np.isinf(x_val).any())

    print("Train zero-variance features:",
          int(np.sum(np.std(x_train, axis=0) == 0)))

    print("Validation zero-variance features:",
          int(np.sum(np.std(x_val, axis=0) == 0)))

    assert x_train.shape == (len(train), len(names))
    assert x_val.shape == (len(val), len(names))
    assert np.isfinite(x_train).all()
    assert np.isfinite(x_val).all()

print("\nALL CHECKS PASSED")
