import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

from src.data import load_metadata, build_table, split_table
from src.predict import load_model

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_DIR = Path(
    "artifacts/cnn1d_20261208_152621_1abde5"
)

PREDICTION_FILE = MODEL_DIR / "test_predictions.npz"

OUTPUT_DIR = Path(
    "artifacts/error_analysis/cnn_rhythm"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_ROOT = "data"

LABELS = [
    "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"
]

# ==========================================
# 2. LOAD TEST PREDICTIONS
# ==========================================

print("Loading CNN Rhythm Test predictions...")

saved = np.load(PREDICTION_FILE)

y_true = saved["y_true"].astype(int)
probabilities = saved["probabilities"].astype(float)
saved_labels = saved["labels"].tolist()

assert saved_labels == LABELS, "Label order mismatch."
assert y_true.shape == probabilities.shape
assert y_true.shape == (2098, 12)
assert np.isfinite(probabilities).all()

# ==========================================
# 3. LOAD ORIGINAL THRESHOLDS
# ==========================================

print("Loading original CNN Rhythm thresholds...")

artifact = load_model(str(MODEL_DIR))

assert artifact["kind"] == "cnn"

thresholds = np.asarray(
    artifact["thresholds"],
    dtype=float
)

assert thresholds.shape == (12,)

print("Original thresholds:")
for label, threshold in zip(LABELS, thresholds):
    print(f"{label:8s}: {threshold:.4f}")

# ==========================================
# 4. RECONSTRUCT TEST ECG IDS
# ==========================================

print("\nLoading PTB-XL metadata...")

db, scp = load_metadata(DATA_ROOT)

df = build_table(
    db,
    scp,
    mode="rhythm",
    labels=LABELS
)

splits = split_table(df)
test_df = splits["test"].reset_index(drop=True)

assert len(test_df) == len(y_true), (
    "Test metadata and predictions have different lengths. "
    "Cannot safely associate ECG IDs with predictions."
)

if "ecg_id" not in test_df.columns:
    raise KeyError("ecg_id column not found in test metadata.")

ecg_ids = test_df["ecg_id"].to_numpy()

if "ecg_ids" in saved.files:
    saved_ids = saved["ecg_ids"]
    assert np.array_equal(ecg_ids, saved_ids), (
        "ECG ID ordering does not match saved predictions."
    )

print("Test records:", len(ecg_ids))
print("ECG ID mapping: verified by split order and record count.")

# ==========================================
# 5. PREDICT USING ORIGINAL THRESHOLDS
# ==========================================

y_pred = (
    probabilities >= thresholds.reshape(1, -1)
).astype(int)

# ==========================================
# 6. PER-LABEL ERROR ANALYSIS
# ==========================================

summary_rows = []
error_rows = []

for j, label in enumerate(LABELS):

    yt = y_true[:, j]
    yp = y_pred[:, j]
    prob = probabilities[:, j]
    threshold = thresholds[j]

    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())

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

    summary_rows.append({
        "label": label,
        "n_positive": int(yt.sum()),
        "threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "F1": f1
    })

    # False Positive records
    fp_indices = np.where(
        (yt == 0) & (yp == 1)
    )[0]

    for i in fp_indices:
        error_rows.append({
            "ecg_id": int(ecg_ids[i]),
            "label": label,
            "error_type": "FP",
            "true_label": 0,
            "predicted_label": 1,
            "probability": float(prob[i]),
            "threshold": float(threshold),
            "distance_from_threshold": float(prob[i] - threshold)
        })

    # False Negative records
    fn_indices = np.where(
        (yt == 1) & (yp == 0)
    )[0]

    for i in fn_indices:
        error_rows.append({
            "ecg_id": int(ecg_ids[i]),
            "label": label,
            "error_type": "FN",
            "true_label": 1,
            "predicted_label": 0,
            "probability": float(prob[i]),
            "threshold": float(threshold),
            "distance_from_threshold": float(prob[i] - threshold)
        })

summary_df = pd.DataFrame(summary_rows)
errors_df = pd.DataFrame(error_rows)

# ==========================================
# 7. OVERALL SUMMARY
# ==========================================

total_fp = int(summary_df["FP"].sum())
total_fn = int(summary_df["FN"].sum())
total_tp = int(summary_df["TP"].sum())
total_tn = int(summary_df["TN"].sum())

overall = pd.DataFrame([{
    "total_TP": total_tp,
    "total_FP": total_fp,
    "total_FN": total_fn,
    "total_TN": total_tn,
    "macro_precision": summary_df["precision"].mean(),
    "macro_recall": summary_df["recall"].mean(),
    "macro_F1": summary_df["F1"].mean(),
    "total_errors": total_fp + total_fn
}])

# ==========================================
# 8. SAVE CSV FILES
# ==========================================

summary_df.to_csv(
    OUTPUT_DIR / "per_label_error_summary.csv",
    index=False
)

errors_df.to_csv(
    OUTPUT_DIR / "all_misclassified_ecgs.csv",
    index=False
)

overall.to_csv(
    OUTPUT_DIR / "overall_error_summary.csv",
    index=False
)

fp_df = errors_df[
    errors_df["error_type"] == "FP"
].copy()

fn_df = errors_df[
    errors_df["error_type"] == "FN"
].copy()

fp_df.to_csv(
    OUTPUT_DIR / "false_positives.csv",
    index=False
)

fn_df.to_csv(
    OUTPUT_DIR / "false_negatives.csv",
    index=False
)

# ==========================================
# 9. ERROR CHART
# ==========================================

x = np.arange(len(LABELS))
width = 0.36

fig, ax = plt.subplots(figsize=(14, 6))

ax.bar(
    x - width / 2,
    summary_df["FP"],
    width,
    label="False Positive"
)

ax.bar(
    x + width / 2,
    summary_df["FN"],
    width,
    label="False Negative"
)

ax.set_xticks(x)
ax.set_xticklabels(LABELS)

ax.set_xlabel("Rhythm labels")
ax.set_ylabel("Number of errors")
ax.set_title("CNN Rhythm - False Positive vs False Negative")

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fp_fn_by_label.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 10. PRINT RESULTS
# ==========================================

print("\nOVERALL ERROR SUMMARY:")
print(overall.round(5).to_string(index=False))

print("\nPER-LABEL ERROR SUMMARY:")
print(summary_df.round(4).to_string(index=False))

print("\nERROR COUNTS:")
print("Total FP:", total_fp)
print("Total FN:", total_fn)
print("Total errors:", total_fp + total_fn)

print("\nTOP 5 LABELS BY FP:")
print(
    summary_df.nlargest(5, "FP")[
        ["label", "FP", "FN"]
    ].to_string(index=False)
)

print("\nTOP 5 LABELS BY FN:")
print(
    summary_df.nlargest(5, "FN")[
        ["label", "FP", "FN"]
    ].to_string(index=False)
)

print("\nSUCCESS!")
print("Output directory:", OUTPUT_DIR)
print("- per_label_error_summary.csv")
print("- all_misclassified_ecgs.csv")
print("- false_positives.csv")
print("- false_negatives.csv")
print("- overall_error_summary.csv")
print("- fp_fn_by_label.png")
