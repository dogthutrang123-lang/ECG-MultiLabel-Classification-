import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from src.data import load_metadata, build_table, split_table, read_ecg
from src.predict import load_model

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_ROOT = "data"

MODEL_DIR = Path(
    "artifacts/cnn1d_20261208_152621_1abde5"
)

ERROR_DIR = Path(
    "artifacts/error_analysis/cnn_rhythm"
)

OUTPUT_DIR = Path(
    "artifacts/error_analysis/sarrh_false_positives"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = [
    "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"
]

LEAD_NAMES = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

TARGET_LABEL = "SARRH"
N_SAMPLES = 20
FS = 100

# ==========================================
# 2. LOAD SAVED PREDICTIONS AND ERRORS
# ==========================================

print("Loading saved predictions and error list...")

saved = np.load(MODEL_DIR / "test_predictions.npz")

y_true = saved["y_true"].astype(int)
probabilities = saved["probabilities"].astype(float)

artifact = load_model(str(MODEL_DIR))
thresholds = np.asarray(artifact["thresholds"], dtype=float)

y_pred = (
    probabilities >= thresholds.reshape(1, -1)
).astype(int)

errors = pd.read_csv(
    ERROR_DIR / "false_positives.csv"
)

sarrh_errors = errors[
    (errors["label"] == TARGET_LABEL) &
    (errors["error_type"] == "FP")
].copy()

if sarrh_errors.empty:
    raise ValueError("No SARRH False Positive records found.")

# Chọn các trường hợp mô hình có xác suất SARRH cao nhất.
sarrh_errors = sarrh_errors.sort_values(
    "probability",
    ascending=False
).head(N_SAMPLES)

print("Selected SARRH False Positives:", len(sarrh_errors))

# ==========================================
# 3. LOAD AND VERIFY TEST METADATA
# ==========================================

print("\nLoading PTB-XL metadata...")

db, scp = load_metadata(DATA_ROOT)

df = build_table(
    db,
    scp,
    mode="rhythm",
    labels=LABELS
)

test_df = split_table(df)["test"].reset_index(drop=True)

assert len(test_df) == len(y_true), (
    "Test metadata and predictions have different lengths."
)

ecg_ids = test_df["ecg_id"].to_numpy()

if "ecg_ids" in saved.files:
    assert np.array_equal(ecg_ids, saved["ecg_ids"]), (
        "ECG ID order mismatch."
    )

id_to_index = {
    int(ecg_id): i
    for i, ecg_id in enumerate(ecg_ids)
}

# ==========================================
# 4. PREPARE SUMMARY
# ==========================================

summary_rows = []

for _, error in sarrh_errors.iterrows():

    ecg_id = int(error["ecg_id"])

    if ecg_id not in id_to_index:
        raise ValueError(f"ECG ID {ecg_id} not found in Test metadata.")

    idx = id_to_index[ecg_id]

    true_labels = [
        LABELS[j]
        for j in range(len(LABELS))
        if y_true[idx, j] == 1
    ]

    predicted_labels = [
        LABELS[j]
        for j in range(len(LABELS))
        if y_pred[idx, j] == 1
    ]

    row = {
        "ecg_id": ecg_id,
        "target_label": TARGET_LABEL,
        "error_type": "FP",
        "sarrh_probability": float(probabilities[idx, LABELS.index(TARGET_LABEL)]),
        "sarrh_threshold": float(thresholds[LABELS.index(TARGET_LABEL)]),
        "true_labels": "; ".join(true_labels),
        "predicted_labels": "; ".join(predicted_labels)
    }

    for j, label in enumerate(LABELS):
        row[f"prob_{label}"] = float(probabilities[idx, j])
        row[f"threshold_{label}"] = float(thresholds[j])

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "selected_sarrh_fp_cases.csv",
    index=False
)

# ==========================================
# 5. PLOT 12-LEAD ECG WAVEFORMS
# ==========================================

print("\nGenerating ECG waveform plots...")

for case_number, (_, error) in enumerate(
    sarrh_errors.iterrows(),
    start=1
):

    ecg_id = int(error["ecg_id"])
    idx = id_to_index[ecg_id]

    row = test_df.iloc[idx]

    x, actual_fs = read_ecg(
        row,
        DATA_ROOT,
        fs=FS
    )

    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError(
            f"Unexpected ECG shape for ECG {ecg_id}: {x.shape}"
        )

    time = np.arange(len(x)) / actual_fs

    fig, axes = plt.subplots(
        4, 3,
        figsize=(16, 10),
        sharex=True
    )

    axes = axes.flatten()

    for lead_idx, ax in enumerate(axes):

        ax.plot(
            time,
            x[:, lead_idx],
            linewidth=0.7
        )

        ax.set_title(LEAD_NAMES[lead_idx])
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.25)

    for ax in axes[-3:]:
        ax.set_xlabel("Time (seconds)")

    true_labels = summary_df.iloc[case_number - 1]["true_labels"]
    predicted_labels = summary_df.iloc[case_number - 1]["predicted_labels"]

    sarrh_prob = probabilities[
        idx, LABELS.index(TARGET_LABEL)
    ]

    fig.suptitle(
        f"ECG ID {ecg_id} | SARRH False Positive\n"
        f"SARRH probability={sarrh_prob:.4f} | "
        f"Threshold={thresholds[LABELS.index(TARGET_LABEL)]:.2f}\n"
        f"True labels: {true_labels}\n"
        f"Predicted labels: {predicted_labels}",
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0, 1, 0.88])

    output_file = OUTPUT_DIR / (
        f"ECG_{ecg_id}_SARRH_FP.png"
    )

    plt.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"[{case_number}/{len(sarrh_errors)}] "
        f"Saved ECG {ecg_id}"
    )

# ==========================================
# 6. SAVE ANALYSIS NOTES
# ==========================================

notes = [
    "SARRH FALSE POSITIVE INSPECTION",
    f"Number of selected ECGs: {len(sarrh_errors)}",
    "Selection: Highest SARRH probability among False Positives",
    "Dataset split: Test",
    "Sampling frequency: 100 Hz",
    "ECG leads: 12",
    "",
    "Important:",
    "- These ECGs are model errors under the saved reference labels.",
    "- A False Positive does not automatically mean the ECG waveform",
    "  has no clinical evidence of arrhythmia.",
    "- Visual inspection is exploratory and does not establish",
    "  a clinical diagnosis or prove dataset label errors."
]

with open(
    OUTPUT_DIR / "README.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(notes))

print("\nSUCCESS!")
print("Output directory:", OUTPUT_DIR)
print("- selected_sarrh_fp_cases.csv")
print("- ECG_<id>_SARRH_FP.png (up to 20 images)")
print("- README.txt")
