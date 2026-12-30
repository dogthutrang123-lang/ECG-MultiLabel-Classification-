from pathlib import Path
import numpy as np

from src.data import (
    load_metadata,
    build_table,
    split_table,
    targets,
    DIAGNOSTIC_LABELS,
)

root = Path("data")
labels = DIAGNOSTIC_LABELS

db, scp = load_metadata(root)
df = build_table(db, scp, mode="diagnostic")
splits = split_table(df)

print("DIAGNOSTIC LABELS:", labels)

for split_name in ("train", "val", "test"):

    frame = splits[split_name]

    y = targets(frame, labels).astype(np.int32)

    print(f"\n========== {split_name.upper()} ==========")
    print("Records:", len(frame))
    print("Target shape:", y.shape)

    for j, label in enumerate(labels):

        positive = int(y[:, j].sum())
        negative = int(len(y) - positive)

        positive_rate = positive / len(y) * 100

        print(
            f"{label:8s} | "
            f"Positive: {positive:6d} | "
            f"Negative: {negative:6d} | "
            f"Positive rate: {positive_rate:6.2f}%"
        )

    print("Contains NaN:", np.isnan(y).any())
    print("Contains Inf:", np.isinf(y).any())

print("\nLABEL DISTRIBUTION CHECK COMPLETED")
