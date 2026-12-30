
from pathlib import Path
import numpy as np

from src.data import load_metadata, build_table, RHYTHM_LABELS
from src.models import _split_data

db, scp = load_metadata(Path("data"))
df = build_table(db, scp, mode="rhythm", labels=RHYTHM_LABELS)

train, val, test, full = _split_data(
    df, RHYTHM_LABELS, 0
)

rng = np.random.default_rng(42)

indices = rng.choice(
    len(full),
    size=500,
    replace=False,
)

random_subset = full.iloc[indices]

print("RANDOM SAMPLE SIZE:", len(random_subset))
print("\nRANDOM SAMPLE POSITIVE COUNTS:")

for label in RHYTHM_LABELS:
    count = sum(
        label in codes
        for codes in random_subset["_labels"]
    )
    print(f"{label}: {count}")

print("\nFULL TRAIN POSITIVE COUNTS:")

for label in RHYTHM_LABELS:
    count = sum(
        label in codes
        for codes in full["_labels"]
    )
    print(f"{label}: {count}")
