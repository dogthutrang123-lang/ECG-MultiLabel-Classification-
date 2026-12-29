from pathlib import Path

from src.data import load_metadata, build_table, get_labels
from src.models import train_cnn


def main():
    print("===== 1. LOAD PTB-XL METADATA =====")

    root = Path("data")
    db, scp = load_metadata(root)

    print("Database:", db.shape)
    print("SCP:", scp.shape)

    print("\n===== 2. BUILD DIAGNOSTIC DATASET =====")

    df = build_table(db, scp, "diagnostic")
    labels = get_labels("diagnostic")

    print("Dataset shape:", df.shape)
    print("Labels:", labels)

    print("\n===== 3. CNN TRAINING TEST =====")
    print("Sampling rate: 100 Hz")
    print("Training limit: 32 records")
    print("Epochs: 1")
    print("Batch size: 8")

    folder = train_cnn(
        df=df,
        root=root,
        labels=labels,
        fs=100,
        limit=32,
        epochs=1,
        batch=8
    )

    print("\n===== 4. TRAINING TEST COMPLETED =====")
    print("Experiment folder:", folder)

    expected_files = [
        "model.pt",
        "training_history.json",
        "metadata.json",
        "per_label_metrics.csv",
        "summary_metrics.json"
    ]

    for filename in expected_files:
        path = Path(folder) / filename
        print(filename, ":", "EXISTS" if path.exists() else "MISSING")


if __name__ == "__main__":
    main()
