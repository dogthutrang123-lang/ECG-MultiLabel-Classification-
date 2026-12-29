
from pathlib import Path

from src.data import load_metadata, build_table
from src.models import _split_data
from src.data import RHYTHM_LABELS

# Load full PTB-XL metadata
db, scp = load_metadata(Path("data"))

# Build rhythm classification dataset
df = build_table(
    db,
    scp,
    mode="rhythm",
    labels=RHYTHM_LABELS,
)

# Select 500 training records
train, val, test, train_full = _split_data(
    df,
    RHYTHM_LABELS,
    500,
)

print("TRAIN SIZE:", len(train))
print("FULL TRAIN SIZE:", len(train_full))
print("VALIDATION SIZE:", len(val))
print("TEST SIZE:", len(test))

print("\nTRAIN POSITIVE COUNTS:")

for label in RHYTHM_LABELS:
    count = sum(
        label in codes
        for codes in train["_labels"]
    )
    print(f"{label}: {count}")

print("\nVALIDATION POSITIVE COUNTS:")

for label in RHYTHM_LABELS:
    count = sum(
        label in codes
        for codes in val["_labels"]
    )
    print(f"{label}: {count}")

print("\nTEST POSITIVE COUNTS:")

for label in RHYTHM_LABELS:
    count = sum(
        label in codes
        for codes in test["_labels"]
    )
    print(f"{label}: {count}")

