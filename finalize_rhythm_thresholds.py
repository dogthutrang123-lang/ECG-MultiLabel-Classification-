import json
import shutil
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    hamming_loss
)

SOURCE = Path("artifacts/cnn1d_20261208_152621_1abde5")
OUTPUT = Path("artifacts/cnn1d_20261208_152621_1abde5_threshold_v2")

LABELS = [
    "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"
]

print("1. Loading Validation and Test predictions...")

val = np.load(SOURCE / "validation_predictions.npz")
test = np.load(SOURCE / "test_predictions.npz")

yv = val["y_true"].astype(int)
pv = val["probabilities"]
yt = test["y_true"].astype(int)
pt = test["probabilities"]

assert val["labels"].tolist() == LABELS
assert test["labels"].tolist() == LABELS
assert yv.shape == (2100, 12)
assert yt.shape == (2098, 12)
assert np.isfinite(pv).all() and np.isfinite(pt).all()

checkpoint = torch.load(
    SOURCE / "model.pt",
    map_location="cpu",
    weights_only=False
)

old_thresholds = np.asarray(
    checkpoint["thresholds"], dtype=np.float32
)

print("2. Optimizing 12 thresholds using Validation only...")

new_thresholds = []
threshold_rows = []

for j, label in enumerate(LABELS):
    y = yv[:, j]
    p = pv[:, j]

    candidates = np.unique(p)
    best_f1 = -1
    best_t = float(old_thresholds[j])

    scores = []

    for threshold in candidates:
        pred = (p >= threshold).astype(int)
        score = f1_score(y, pred, zero_division=0)
        scores.append((float(score), float(threshold)))

    best_f1 = max(score for score, _ in scores)

    # If tied, choose threshold closest to the original threshold.
    tied = [
        threshold for score, threshold in scores
        if np.isclose(score, best_f1)
    ]
    best_t = min(
        tied,
        key=lambda t: abs(t - float(old_thresholds[j]))
    )

    new_thresholds.append(best_t)

    threshold_rows.append({
        "label": label,
        "positive_validation": int(y.sum()),
        "old_threshold": float(old_thresholds[j]),
        "new_threshold": best_t,
        "validation_best_f1": best_f1
    })

new_thresholds = np.asarray(new_thresholds, dtype=np.float32)

print("\nNEW THRESHOLDS:")
print(pd.DataFrame(threshold_rows).round(4).to_string(index=False))

def evaluate(y, probabilities, thresholds):
    pred = (probabilities >= thresholds.reshape(1, -1)).astype(int)

    rows = []
    for j, label in enumerate(LABELS):
        rows.append({
            "label": label,
            "n_positive": int(y[:, j].sum()),
            "precision": precision_score(
                y[:, j], pred[:, j], zero_division=0
            ),
            "recall": recall_score(
                y[:, j], pred[:, j], zero_division=0
            ),
            "f1": f1_score(
                y[:, j], pred[:, j], zero_division=0
            ),
            "tp": int(((y[:, j] == 1) & (pred[:, j] == 1)).sum()),
            "fp": int(((y[:, j] == 0) & (pred[:, j] == 1)).sum()),
            "fn": int(((y[:, j] == 1) & (pred[:, j] == 0)).sum()),
            "threshold": float(thresholds[j])
        })

    metrics = {
        "macro_precision": precision_score(
            y, pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y, pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "micro_precision": precision_score(
            y, pred, average="micro", zero_division=0
        ),
        "micro_recall": recall_score(
            y, pred, average="micro", zero_division=0
        ),
        "micro_f1": f1_score(
            y, pred, average="micro", zero_division=0
        ),
        "weighted_precision": precision_score(
            y, pred, average="weighted", zero_division=0
        ),
        "weighted_recall": recall_score(
            y, pred, average="weighted", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, pred, average="weighted", zero_division=0
        ),
        "hamming_loss": hamming_loss(y, pred),
        "macro_auroc": float(np.mean([
            roc_auc_score(y[:, j], probabilities[:, j])
            for j in range(y.shape[1])
        ])),
        "macro_auprc": float(np.mean([
            average_precision_score(y[:, j], probabilities[:, j])
            for j in range(y.shape[1])
        ]))
    }

    return metrics, pd.DataFrame(rows)

print("\n3. Evaluating original thresholds on Test...")
old_metrics, old_per_label = evaluate(
    yt, pt, old_thresholds
)

print("4. Evaluating new thresholds on Test...")
new_metrics, new_per_label = evaluate(
    yt, pt, new_thresholds
)

comparison = pd.DataFrame([
    {"metric": k, "old": old_metrics[k], "new": new_metrics[k]}
    for k in old_metrics
])

print("\nTEST METRICS COMPARISON:")
print(comparison.round(5).to_string(index=False))

print("\nTEST PER-LABEL RESULTS:")
print(new_per_label.round(4).to_string(index=False))

print("\n5. Saving new model version...")

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Original files were not overwritten."
    )

OUTPUT.mkdir(parents=True)

shutil.copy2(SOURCE / "model.pt", OUTPUT / "model.pt")
shutil.copy2(
    SOURCE / "experiment_metadata.json",
    OUTPUT / "experiment_metadata.json"
)

checkpoint["thresholds"] = new_thresholds
torch.save(checkpoint, OUTPUT / "model.pt")

metadata_path = OUTPUT / "experiment_metadata.json"
with open(metadata_path, "r", encoding="utf-8") as f:
    metadata = json.load(f)

metadata["thresholds"] = {
    label: float(threshold)
    for label, threshold in zip(LABELS, new_thresholds)
}
metadata["threshold_selection"] = (
    "Per-label maximum F1 selected using Validation set only"
)
metadata["threshold_version"] = "v2"

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

np.savez_compressed(
    OUTPUT / "test_predictions.npz",
    y_true=yt.astype(np.float32),
    probabilities=pt.astype(np.float32),
    labels=np.array(LABELS)
)

comparison.to_csv(OUTPUT / "threshold_test_comparison.csv", index=False)
new_per_label.to_csv(OUTPUT / "per_label_metrics.csv", index=False)
pd.DataFrame(threshold_rows).to_csv(
    OUTPUT / "selected_thresholds.csv", index=False
)

with open(OUTPUT / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(new_metrics, f, indent=2, ensure_ascii=False)

print("\nSUCCESS!")
print("New model:", OUTPUT)
print("Original model remains unchanged.")
print("Thresholds selected exclusively on Validation.")
