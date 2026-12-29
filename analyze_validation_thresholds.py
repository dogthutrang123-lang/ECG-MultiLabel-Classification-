import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    precision_recall_curve, average_precision_score
)
from src.predict import load_model

folder = Path("artifacts/cnn1d_20261208_152621_1abde5")
data = np.load(folder / "validation_predictions.npz")

y_true = data["y_true"]
probs = data["probabilities"]
labels = data["labels"].tolist()

artifact = load_model(folder)
current_thresholds = artifact["thresholds"]

rows = []

for j, label in enumerate(labels):
    y = y_true[:, j].astype(int)
    p = probs[:, j]
    old_t = float(current_thresholds[j])

    pred = (p >= old_t).astype(int)

    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    auprc = average_precision_score(y, p) if y.sum() else np.nan

    precisions, recalls, thresholds = precision_recall_curve(y, p)

    if len(thresholds) > 0 and y.sum() > 0:
        f1_values = (
            2 * precisions[:-1] * recalls[:-1]
            / (precisions[:-1] + recalls[:-1] + 1e-12)
        )
        best_idx = int(np.argmax(f1_values))
        best_t = float(thresholds[best_idx])
        best_f1 = float(f1_values[best_idx])
    else:
        best_t = np.nan
        best_f1 = np.nan

    rows.append({
        "label": label,
        "n_positive": int(y.sum()),
        "current_threshold": old_t,
        "current_precision": precision,
        "current_recall": recall,
        "current_f1": f1,
        "validation_auprc": auprc,
        "best_validation_threshold": best_t,
        "best_validation_f1": best_f1
    })

result = pd.DataFrame(rows)
output = folder / "validation_threshold_analysis.csv"
result.to_csv(output, index=False)

print("\nVALIDATION THRESHOLD ANALYSIS")
print(result.round(4).to_string(index=False))
print("\nSaved:", output)
