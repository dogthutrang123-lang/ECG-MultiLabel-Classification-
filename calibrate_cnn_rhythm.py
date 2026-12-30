import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_DIR = Path(
    "artifacts/cnn1d_20261208_152621_1abde5"
)

VAL_FILE = MODEL_DIR / "validation_predictions.npz"
TEST_FILE = MODEL_DIR / "test_predictions.npz"

OUTPUT_DIR = Path(
    "artifacts/calibration/cnn_rhythm_platt"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_POSITIVES = 30
MIN_NEGATIVES = 30
N_BINS = 10

# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading Validation and Test predictions...")

val = np.load(VAL_FILE)
test = np.load(TEST_FILE)

yv = val["y_true"].astype(int)
pv = val["probabilities"].astype(float)

yt = test["y_true"].astype(int)
pt = test["probabilities"].astype(float)

labels = val["labels"].tolist()

assert test["labels"].tolist() == labels
assert yv.shape == pv.shape
assert yt.shape == pt.shape
assert yv.shape[1] == 12
assert np.isfinite(pv).all()
assert np.isfinite(pt).all()

print("Validation:", yv.shape)
print("Test:", yt.shape)
print("Labels:", labels)

# ==========================================
# 3. PLATT SCALING
# ==========================================

def probability_to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


calibrators = {}
calibration_status = {}

calibrated_test = pt.copy()

print("\nFitting Platt Scaling on Validation only...")

for j, label in enumerate(labels):

    y = yv[:, j]
    p = pv[:, j]

    positives = int(y.sum())
    negatives = int(len(y) - positives)

    if (
        positives < MIN_POSITIVES
        or negatives < MIN_NEGATIVES
    ):
        calibrators[label] = None
        calibration_status[label] = "SKIPPED: insufficient samples"

        print(
            f"{label}: SKIPPED "
            f"(positive={positives}, negative={negatives})"
        )
        continue

    calibrator = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000
    )

    calibrator.fit(
        probability_to_logit(p),
        y
    )

    calibrated_test[:, j] = calibrator.predict_proba(
        probability_to_logit(pt[:, j])
    )[:, 1]

    calibrators[label] = calibrator
    calibration_status[label] = "CALIBRATED"

    print(
        f"{label}: CALIBRATED "
        f"(positive={positives}, negative={negatives})"
    )

# ==========================================
# 4. ECE FUNCTION
# ==========================================

def calculate_ece(y, p, n_bins=10):

    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):

        if i == n_bins - 1:
            mask = (
                (p >= edges[i]) &
                (p <= edges[i + 1])
            )
        else:
            mask = (
                (p >= edges[i]) &
                (p < edges[i + 1])
            )

        if mask.sum() == 0:
            continue

        confidence = p[mask].mean()
        frequency = y[mask].mean()

        ece += (
            mask.sum() / len(y)
        ) * abs(confidence - frequency)

    return float(ece)


# ==========================================
# 5. EVALUATE ON TEST
# ==========================================

print("\nEvaluating calibration on Test...")

rows = []

for j, label in enumerate(labels):

    y = yt[:, j]

    original = pt[:, j]
    calibrated = calibrated_test[:, j]

    original_brier = brier_score_loss(y, original)
    calibrated_brier = brier_score_loss(y, calibrated)

    original_ece = calculate_ece(y, original, N_BINS)
    calibrated_ece = calculate_ece(y, calibrated, N_BINS)

    rows.append({
        "label": label,
        "status": calibration_status[label],
        "n_positive_test": int(y.sum()),
        "original_brier": original_brier,
        "calibrated_brier": calibrated_brier,
        "brier_improvement": (
            original_brier - calibrated_brier
        ),
        "original_ece": original_ece,
        "calibrated_ece": calibrated_ece,
        "ece_improvement": (
            original_ece - calibrated_ece
        )
    })

results = pd.DataFrame(rows)

results.to_csv(
    OUTPUT_DIR / "platt_test_comparison.csv",
    index=False
)

print("\nTEST CALIBRATION COMPARISON:")
print(results.round(5).to_string(index=False))

print("\nMACRO BRIER")
print("Original:", round(
    results["original_brier"].mean(), 5
))
print("Calibrated:", round(
    results["calibrated_brier"].mean(), 5
))

print("\nMACRO ECE")
print("Original:", round(
    results["original_ece"].mean(), 5
))
print("Calibrated:", round(
    results["calibrated_ece"].mean(), 5
))

# ==========================================
# 6. SAVE CALIBRATORS
# ==========================================

joblib.dump(
    {
        "labels": labels,
        "calibrators": calibrators,
        "status": calibration_status,
        "method": "Per-label Platt Scaling",
        "fit_data": "Validation only",
        "minimum_positives": MIN_POSITIVES,
        "minimum_negatives": MIN_NEGATIVES
    },
    OUTPUT_DIR / "platt_calibrators.joblib"
)

np.savez_compressed(
    OUTPUT_DIR / "calibrated_test_predictions.npz",
    y_true=yt,
    probabilities=calibrated_test,
    original_probabilities=pt,
    labels=np.array(labels)
)

# ==========================================
# 7. RELIABILITY DIAGRAM ON TEST
# ==========================================

fig, axes = plt.subplots(
    3, 4,
    figsize=(18, 12)
)

axes = axes.flatten()

for j, label in enumerate(labels):

    ax = axes[j]

    y = yt[:, j]

    for probabilities, name in [
        (pt[:, j], "Original"),
        (calibrated_test[:, j], "Platt")
    ]:

        edges = np.linspace(0, 1, N_BINS + 1)

        x_values = []
        y_values = []

        for i in range(N_BINS):

            if i == N_BINS - 1:
                mask = (
                    (probabilities >= edges[i]) &
                    (probabilities <= edges[i + 1])
                )
            else:
                mask = (
                    (probabilities >= edges[i]) &
                    (probabilities < edges[i + 1])
                )

            if mask.sum() == 0:
                continue

            x_values.append(probabilities[mask].mean())
            y_values.append(y[mask].mean())

        ax.plot(
            x_values,
            y_values,
            marker="o",
            label=name
        )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        label="Perfect"
    )

    ax.set_title(label)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

plt.suptitle(
    "CNN Rhythm - Original vs Platt Calibration (Test)",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "platt_reliability_test.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSUCCESS!")
print("Output:", OUTPUT_DIR)
print("- platt_calibrators.joblib")
print("- platt_test_comparison.csv")
print("- calibrated_test_predictions.npz")
print("- platt_reliability_test.png")
