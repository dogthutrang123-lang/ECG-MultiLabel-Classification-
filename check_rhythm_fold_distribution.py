
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    load_metadata,
    build_table,
    targets,
    RHYTHM_LABELS,
)

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_FILE = PROJECT_ROOT / "rhythm_split_distribution.csv"


def main():
    print("=" * 60)
    print("RHYTHM LABEL DISTRIBUTION - 12 LABELS")
    print("=" * 60)

    # 1. Load metadata
    db, scp = load_metadata(DATA_DIR)

    # 2. Build Rhythm dataset
    df = build_table(
        db,
        scp,
        mode="rhythm",
        labels=RHYTHM_LABELS,
    )

    if df.empty:
        raise RuntimeError("No Rhythm records found.")

    print("Total Rhythm records:", len(df))
    print("Number of labels:", len(RHYTHM_LABELS))

    # 3. Generate multi-label target matrix
    Y = targets(df, RHYTHM_LABELS)

    if Y.shape != (len(df), len(RHYTHM_LABELS)):
        raise ValueError(
            f"Unexpected target shape: {Y.shape}"
        )

    # 4. Create label DataFrame
    label_df = pd.DataFrame(
        Y,
        columns=RHYTHM_LABELS,
        index=df.index,
    )

    # 5. Assign official PTB-XL splits
    split_df = df[["strat_fold"]].copy()

    split_df["split"] = split_df["strat_fold"].apply(
        lambda fold:
            "Train" if fold <= 8
            else "Validation" if fold == 9
            else "Test"
    )

    # 6. Combine split information and labels
    combined = pd.concat(
        [split_df[["split"]], label_df],
        axis=1,
    )

    split_order = ["Train", "Validation", "Test"]

    result = (
        combined.groupby("split")[RHYTHM_LABELS]
        .sum()
        .reindex(split_order)
        .astype(int)
    )

    result.index.name = "split"

    # 7. Display results
    print("\n=== RHYTHM LABEL DISTRIBUTION ===")
    print(result.to_string())

    # 8. Verify label columns
    if list(result.columns) != RHYTHM_LABELS:
        raise RuntimeError("Label columns do not match.")

    # Verify split record counts
    split_counts = combined["split"].value_counts()

    print("\n=== RECORD COUNTS ===")
    for split in split_order:
        print(f"{split}: {split_counts.get(split, 0)}")

    if int(split_counts.sum()) != len(df):
        raise RuntimeError("Split record counts do not match.")

    # 9. Save CSV
    result.to_csv(
        OUTPUT_FILE,
        encoding="utf-8-sig",
    )

    print("\nSaved:", OUTPUT_FILE)
    print("Verification: PASSED")


if __name__ == "__main__":
    main()
