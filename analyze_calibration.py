import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import brier_score_loss

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_DIR = Path(
    "artifacts/cnn1d_20261208_152621_1abde5"
)

PREDICTION_FILE = MODEL_DIR / "validation_predictions.npz"

OUTPUT_DIR = Path(
    "artifacts/calibration/cnn_rhythm_validation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BINS = 10

print("Loading Validation predictions...")

data = np.load(PREDICTION_FILE)

y_true = data["y_true"].astype(int)
y_prob = data["probabilities"]
labels = data["labels"].tolist()

assert y_true.shape == y_prob.shape
assert y_true.shape[1] == len(labels)
assert np.isfinite(y_prob).all()
assert ((y_prob >= 0) & (y_prob <= 1)).all()

print("Validation records:", len(y_true))
print("Number of labels:", len(labels))


# ==========================================
# 2. CALIBRATION METRICS
# ==========================================

def calculate_ece(y, probabilities, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)

    ece = 0.0
    details = []

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (
                (probabilities >= lower) &
                (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower) &
                (probabilities < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_confidence = float(probabilities[mask].mean())
        actual_frequency = float(y[mask].mean())

        gap = abs(mean_confidence - actual_frequency)

        ece += (count / len(y)) * gap

        details.append({
            "bin": i + 1,
            "lower": lower,
            "upper": upper,
            "count": count,
            "mean_confidence": mean_confidence,
            "actual_frequency": actual_frequency,
            "absolute_gap": gap
        })

    return float(ece), details


results = []
all_bin_details = []

for j, label in enumerate(labels):

    y = y_true[:, j]
    p = y_prob[:, j]

    brier = brier_score_loss(y, p)
    ece, bin_details = calculate_ece(y, p, N_BINS)

    results.append({
        "label": label,
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "brier_score": float(brier),
        "ece": ece
    })

    for item in bin_details:
        item["label"] = label
        all_bin_details.append(item)


# ==========================================
# 3. SAVE TABLES
# ==========================================

metrics_df = pd.DataFrame(results)
bins_df = pd.DataFrame(all_bin_details)

metrics_df.to_csv(
    OUTPUT_DIR / "calibration_metrics.csv",
    index=False
)

bins_df.to_csv(
    OUTPUT_DIR / "calibration_bins.csv",
    index=False
)

print("\nCALIBRATION RESULTS:")
print(metrics_df.round(5).to_string(index=False))

print("\nMACRO BRIER SCORE:",
      round(metrics_df["brier_score"].mean(), 5))

print("MACRO ECE:",
      round(metrics_df["ece"].mean(), 5))


# ==========================================
# 4. RELIABILITY DIAGRAM
# ==========================================

fig, axes = plt.subplots(
    3, 4,
    figsize=(18, 12)
)

axes = axes.flatten()

for j, label in enumerate(labels):

    ax = axes[j]

    y = y_true[:, j]
    p = y_prob[:, j]

    ece, details = calculate_ece(y, p, N_BINS)

    mean_conf = [
        item["mean_confidence"]
        for item in details
    ]

    actual_freq = [
        item["actual_frequency"]
        for item in details
    ]

    counts = [
        item["count"]
        for item in details
    ]

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    ax.plot(
        mean_conf,
        actual_freq,
        marker="o",
        label="Model"
    )

    ax.set_title(
        f"{label} | ECE={ece:.3f} | n+={int(y.sum())}"
    )

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

plt.suptitle(
    "CNN Rhythm - Validation Reliability Diagrams",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "reliability_diagram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSUCCESS!")
print("Output directory:", OUTPUT_DIR)
print("Saved:")
print("- calibration_metrics.csv")
print("- calibration_bins.csv")
print("- reliability_diagram.png")
