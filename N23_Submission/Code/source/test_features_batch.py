
from pathlib import Path
import numpy as np

from src.data import load_metadata, build_table, split_table, read_ecg
from src.models import FILTER_CONFIG, preprocess_ecg
from src.features import extract_features


def main():
    root = Path("data")

    print("Loading PTB-XL metadata...")
    db, scp = load_metadata(root)

    print("Building Diagnostic dataset...")
    df = build_table(db, scp, mode="diagnostic")

    print("Splitting dataset...")
    splits = split_table(df)

    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    print("\nDATA SPLIT")
    print("Train:", train.shape)
    print("Validation:", val.shape)
    print("Test:", test.shape)

    sample = train.head(100)

    results = {
        "v1": [],
        "v2": []
    }

    errors = []

    print("\nExtracting features from 100 records...")

    for i, (_, row) in enumerate(sample.iterrows()):
        try:
            x, fs = read_ecg(row, root, 100)

            x = preprocess_ecg(
                x,
                fs,
                FILTER_CONFIG
            )

            for version in ("v1", "v2"):
                feat = extract_features(
                    x,
                    fs,
                    feature_version=version
                )

                results[version].append(feat)

        except Exception as exc:
            errors.append((i, str(exc)))

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/100 records")

    for version, rows in results.items():
        print(f"\nFEATURE {version.upper()}")

        if not rows:
            print("No valid feature records.")
            continue

        matrix = np.stack(rows)

        print("Shape:", matrix.shape)
        print("Finite:", np.isfinite(matrix).all())
        print(
            "All-zero columns:",
            np.sum(np.all(matrix == 0, axis=0))
        )
        print(
            "Constant columns:",
            np.sum(np.std(matrix, axis=0) == 0)
        )
        print("Min:", matrix.min())
        print("Max:", matrix.max())

    print("\nTEST SUMMARY")
    print("Records tested:", len(sample))
    print("Successful records:", len(sample) - len(errors))
    print("Extraction errors:", len(errors))

    if errors:
        print("\nFirst errors:")
        for error in errors[:5]:
            print(error)

    assert len(errors) == 0, "Feature extraction errors detected."
    assert len(results["v1"]) == len(sample)
    assert len(results["v2"]) == len(sample)

    print("\n100-RECORD FEATURE TEST PASSED")


if __name__ == "__main__":
    main()
