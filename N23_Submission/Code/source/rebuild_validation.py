import numpy as np
from pathlib import Path

from src.data import load_metadata, build_table, split_table, read_ecg
from src.predict import load_model, predict

LABELS = [
    "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"
]

DATA_ROOT = Path("data")
MODEL_DIR = Path("artifacts/cnn1d_20261208_152621_1abde5")
OUTPUT = MODEL_DIR / "validation_predictions.npz"

print("Loading metadata...")
db, scp = load_metadata(DATA_ROOT)

print("Building Rhythm dataset...")
df = build_table(db, scp, mode="rhythm", labels=LABELS)
val_df = split_table(df)["val"]

print("Validation records:", len(val_df))

artifact = load_model(MODEL_DIR)

assert artifact["labels"] == LABELS
assert artifact["fs"] == 100

y_true = np.zeros((len(val_df), 12), dtype=np.float32)
probabilities = np.zeros_like(y_true)
ecg_ids = []

print("Predicting Validation...")

for i, (_, row) in enumerate(val_df.iterrows()):
    x, fs = read_ecg(row, DATA_ROOT, fs=100)
    result = predict(x, fs, artifact)

    true_labels = row["_labels"]

    for j, label in enumerate(LABELS):
        y_true[i, j] = float(label in true_labels)
        probabilities[i, j] = result[j]["Probability"]

    ecg_ids.append(int(row["ecg_id"]))

    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(val_df)}")

assert len(val_df) == 2100
assert np.isfinite(probabilities).all()

np.savez_compressed(
    OUTPUT,
    y_true=y_true,
    probabilities=probabilities,
    labels=np.array(LABELS),
    ecg_ids=np.array(ecg_ids)
)

print("\nSUCCESS!")
print("Saved:", OUTPUT)
print("Prediction shape:", probabilities.shape)
