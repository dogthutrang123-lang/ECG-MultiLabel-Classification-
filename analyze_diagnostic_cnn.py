import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


# =========================================================
# 1. EXPERIMENT DIRECTORY
# =========================================================

folder = Path(
    "artifacts/cnn1d_20261208_120446_86d9ed"
)

output_folder = folder / "diagnostic_analysis"
output_folder.mkdir(exist_ok=True)

# =========================================================
# 2. LOAD SAVED PREDICTIONS AND METADATA
# =========================================================

data = np.load(folder / "test_predictions.npz")

y_true = data["y_true"].astype(int)
probabilities = data["probabilities"]
labels = data["labels"].tolist()

with open(
    folder / "experiment_metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)

thresholds = np.array([
    metadata["thresholds"][label]
    for label in labels
])

if y_true.shape != probabilities.shape:
    raise ValueError("y_true and probabilities have different shapes")

if y_true.shape[1] != len(labels):
    raise ValueError("Number of labels does not match prediction shape")

if not np.isfinite(probabilities).all():
    raise ValueError("Probabilities contain non-finite values")

if np.any((probabilities < 0) | (probabilities > 1)):
    raise ValueError("Probabilities must be between 0 and 1")

# Apply validation-selected thresholds
y_pred = (
    probabilities >= thresholds.reshape(1, -1)
).astype(int)

# =========================================================
# 3. PER-LABEL METRICS
# =========================================================

results = []

print("\n===== DIAGNOSTIC CNN TEST ANALYSIS =====")

for j, label in enumerate(labels):

    yt = y_true[:, j]
    yp = y_pred[:, j]
    prob = probabilities[:, j]

    tn, fp, fn, tp = confusion_matrix(
        yt,
        yp,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        yt, yp, zero_division=0
    )

    recall = recall_score(
        yt, yp, zero_division=0
    )

    f1 = f1_score(
        yt, yp, zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0.0
    )

    auroc = (
        roc_auc_score(yt, prob)
        if len(np.unique(yt)) == 2 else np.nan
    )

    ap = (
        average_precision_score(yt, prob)
        if np.sum(yt == 1) > 0 else np.nan
    )

    results.append({
        "label": label,
        "threshold": float(thresholds[j]),
        "n_positive": int(np.sum(yt == 1)),
        "n_negative": int(np.sum(yt == 0)),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "auroc": float(auroc),
        "average_precision": float(ap),
        "probability_min": float(prob.min()),
        "probability_mean": float(prob.mean()),
        "probability_max": float(prob.max())
    })

    print(f"\nLABEL: {label}")
    print(f"Threshold: {thresholds[j]:.4f}")
    print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"AUROC: {auroc:.4f}")
    print(f"Average Precision: {ap:.4f}")

# Save detailed results
results_df = pd.DataFrame(results)

results_df.to_csv(
    output_folder / "diagnostic_per_label_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

# =========================================================
# 4. CONFUSION MATRIX PLOTS
# =========================================================

for j, label in enumerate(labels):

    yt = y_true[:, j]
    yp = y_pred[:, j]

    tn, fp, fn, tp = confusion_matrix(
        yt,
        yp,
        labels=[0, 1]
    ).ravel()

    matrix = np.array([
        [tn, fp],
        [fn, tp]
    ])

    fig, ax = plt.subplots(figsize=(5, 4))

    image = ax.imshow(matrix)

    ax.set_title(f"Confusion Matrix - {label}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticklabels(["Negative", "Positive"])

    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        output_folder / f"confusion_matrix_{label}.png",
        dpi=200
    )

    plt.close(fig)

# =========================================================
# 5. ROC CURVES
# =========================================================

fig, ax = plt.subplots(figsize=(8, 6))

for j, label in enumerate(labels):

    yt = y_true[:, j]
    prob = probabilities[:, j]

    if len(np.unique(yt)) < 2:
        continue

    fpr, tpr, _ = roc_curve(yt, prob)

    auc = roc_auc_score(yt, prob)

    ax.plot(
        fpr,
        tpr,
        label=f"{label} (AUROC={auc:.3f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

ax.set_title("ROC Curves - Diagnostic CNN")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()
ax.grid(True)
fig.tight_layout()

fig.savefig(
    output_folder / "roc_curves.png",
    dpi=200
)

plt.close(fig)

# =========================================================
# 6. PRECISION-RECALL CURVES
# =========================================================

fig, ax = plt.subplots(figsize=(8, 6))

for j, label in enumerate(labels):

    yt = y_true[:, j]
    prob = probabilities[:, j]

    if np.sum(yt == 1) == 0:
        continue

    precision_curve, recall_curve, _ = (
        precision_recall_curve(yt, prob)
    )

    ap = average_precision_score(yt, prob)

    ax.plot(
        recall_curve,
        precision_curve,
        label=f"{label} (AP={ap:.3f})"
    )

ax.set_title("Precision-Recall Curves - Diagnostic CNN")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend()
ax.grid(True)
fig.tight_layout()

fig.savefig(
    output_folder / "precision_recall_curves.png",
    dpi=200
)

plt.close(fig)

# =========================================================
# 7. SUMMARY
# =========================================================

print("\n===== ANALYSIS SUMMARY =====")

print("Number of test ECG:", len(y_true))
print("Number of labels:", len(labels))

print(
    "Macro F1:",
    f"{results_df['f1'].mean():.4f}"
)

print(
    "Macro AUROC:",
    f"{results_df['auroc'].mean():.4f}"
)

print(
    "Macro Average Precision:",
    f"{results_df['average_precision'].mean():.4f}"
)

print("\nSaved files:")
for path in sorted(output_folder.iterdir()):
    print(path.name)

print("\nDIAGNOSTIC ANALYSIS COMPLETED")
