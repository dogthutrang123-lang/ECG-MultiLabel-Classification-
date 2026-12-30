import json
import numpy as np
from pathlib import Path

folder = Path("artifacts/cnn1d_20261208_112433_ec88fc")

data = np.load(folder / "test_predictions.npz")
y_true = data["y_true"].astype(int)
probabilities = data["probabilities"]
labels = data["labels"].tolist()

with open(folder / "experiment_metadata.json", encoding="utf-8") as f:
    metadata = json.load(f)

thresholds = np.array([
    metadata["thresholds"][label]
    for label in labels
])

y_pred = (probabilities >= thresholds).astype(int)

print("\n===== CONFUSION MATRIX BY LABEL =====")

for j, label in enumerate(labels):
    yt = y_true[:, j]
    yp = y_pred[:, j]

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    print(f"\nLABEL: {label}")
    print("Threshold:", thresholds[j])
    print("TP:", tp)
    print("FP:", fp)
    print("TN:", tn)
    print("FN:", fn)

    print("Probability min:", probabilities[:, j].min())
    print("Probability max:", probabilities[:, j].max())
    print("Probability mean:", probabilities[:, j].mean())

print("\nCONFUSION MATRIX CHECK COMPLETED")
