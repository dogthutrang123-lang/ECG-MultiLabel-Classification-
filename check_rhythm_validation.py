from pathlib import Path
import inspect

from src.data import (
    load_metadata,
    build_table,
    split_table,
    targets,
    RHYTHM_LABELS,
)
from src.models import thresholds_from_val

root = Path("data")
db, scp = load_metadata(root)
df = build_table(db, scp, mode="rhythm")
splits = split_table(df)

for split_name in ("train", "val", "test"):
    frame = splits[split_name]
    y = targets(frame, RHYTHM_LABELS)

    print(f"\n========== {split_name.upper()} ==========")

    for j, label in enumerate(RHYTHM_LABELS):
        positive = int(y[:, j].sum())
        negative = len(frame) - positive

        print(
            f"{label:8s} | "
            f"Positive: {positive:5d} | "
            f"Negative: {negative:5d}"
        )

print("\n========== THRESHOLD SELECTION FUNCTION ==========")
print(inspect.getsource(thresholds_from_val))

print("\nVALIDATION DIAGNOSTIC COMPLETED")
