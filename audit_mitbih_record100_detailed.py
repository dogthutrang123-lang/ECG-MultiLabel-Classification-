import wfdb
import neurokit2 as nk
import numpy as np
import csv
from pathlib import Path

RECORD_PATH = "data/mitbih_test/100"
OUTPUT_DIR = Path("outputs/quality_audit/mitbih_record100")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Đọc dữ liệu
record = wfdb.rdrecord(RECORD_PATH)
ann = wfdb.rdann(RECORD_PATH, "atr")

fs = record.fs
ecg = record.p_signal[:, 0]

# 2. Annotation tham chiếu
beat_symbols = {"N", "A", "V"}

ref_samples = np.array([
    int(sample)
    for sample, symbol in zip(ann.sample, ann.symbol)
    if symbol in beat_symbols
])

ref_symbols = [
    symbol
    for symbol in ann.symbol
    if symbol in beat_symbols
]

# 3. Phát hiện R-peak
_, info = nk.ecg_process(ecg, sampling_rate=fs)

detected_samples = np.sort(
    np.asarray(info["ECG_R_Peaks"], dtype=int)
)

# 4. Ghép một-một theo thứ tự thời gian
def match_peaks(refs, detected, tolerance):
    i = 0
    j = 0
    matches = []
    unmatched_ref = []
    unmatched_detected = []

    while i < len(refs) and j < len(detected):
        diff = int(detected[j]) - int(refs[i])

        if abs(diff) <= tolerance:
            matches.append((int(refs[i]), int(detected[j]), diff))
            i += 1
            j += 1

        elif diff < -tolerance:
            unmatched_detected.append(int(detected[j]))
            j += 1

        else:
            unmatched_ref.append(int(refs[i]))
            i += 1

    unmatched_ref.extend(int(x) for x in refs[i:])
    unmatched_detected.extend(int(x) for x in detected[j:])

    return matches, unmatched_ref, unmatched_detected

# 5. Đánh giá ba mức dung sai
summary_rows = []
detail_rows = []

symbol_by_sample = {
    int(sample): symbol
    for sample, symbol in zip(ann.sample, ann.symbol)
    if symbol in beat_symbols
}

for tolerance_ms in [50, 100, 150]:
    tolerance = round(tolerance_ms * fs / 1000)

    matches, fn_samples, fp_samples = match_peaks(
        ref_samples,
        detected_samples,
        tolerance
    )

    TP = len(matches)
    FP = len(fp_samples)
    FN = len(fn_samples)

    sensitivity = TP / (TP + FN) if TP + FN else 0
    ppv = TP / (TP + FP) if TP + FP else 0
    f1 = (
        2 * sensitivity * ppv / (sensitivity + ppv)
        if sensitivity + ppv else 0
    )

    errors_ms = [
        diff * 1000 / fs
        for _, _, diff in matches
    ]

    summary_rows.append({
        "tolerance_ms": tolerance_ms,
        "tolerance_samples": tolerance,
        "reference_beats": len(ref_samples),
        "detected_peaks": len(detected_samples),
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "Sensitivity": sensitivity,
        "Positive_Predictivity": ppv,
        "F1_score": f1,
        "Mean_absolute_error_ms": (
            np.mean(np.abs(errors_ms)) if errors_ms else 0
        ),
        "Max_absolute_error_ms": (
            np.max(np.abs(errors_ms)) if errors_ms else 0
        )
    })

    for ref, det, diff in matches:
        detail_rows.append({
            "tolerance_ms": tolerance_ms,
            "status": "TP",
            "reference_sample": ref,
            "reference_time_sec": ref / fs,
            "reference_symbol": symbol_by_sample[ref],
            "detected_sample": det,
            "detected_time_sec": det / fs,
            "error_ms": diff * 1000 / fs
        })

    for ref in fn_samples:
        detail_rows.append({
            "tolerance_ms": tolerance_ms,
            "status": "FN",
            "reference_sample": ref,
            "reference_time_sec": ref / fs,
            "reference_symbol": symbol_by_sample[ref],
            "detected_sample": "",
            "detected_time_sec": "",
            "error_ms": ""
        })

    for det in fp_samples:
        detail_rows.append({
            "tolerance_ms": tolerance_ms,
            "status": "FP",
            "reference_sample": "",
            "reference_time_sec": "",
            "reference_symbol": "",
            "detected_sample": det,
            "detected_time_sec": det / fs,
            "error_ms": ""
        })

# 6. Lưu CSV
summary_file = OUTPUT_DIR / "tolerance_comparison.csv"
detail_file = OUTPUT_DIR / "peak_matching_details.csv"

with open(summary_file, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)

with open(detail_file, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=detail_rows[0].keys())
    writer.writeheader()
    writer.writerows(detail_rows)

# 7. In kết quả
print("\n===== DETAILED MIT-BIH RECORD 100 AUDIT =====")
print("Sampling rate:", fs)
print("Reference beats:", len(ref_samples))
print("Detected peaks:", len(detected_samples))

for row in summary_rows:
    print("\nTolerance:", row["tolerance_ms"], "ms")
    print("TP:", row["TP"])
    print("FP:", row["FP"])
    print("FN:", row["FN"])
    print(f"Sensitivity: {row['Sensitivity']:.6f}")
    print(f"Positive Predictivity: {row['Positive_Predictivity']:.6f}")
    print(f"F1-score: {row['F1_score']:.6f}")
    print(f"Mean absolute error: {row['Mean_absolute_error_ms']:.3f} ms")
    print(f"Maximum absolute error: {row['Max_absolute_error_ms']:.3f} ms")

print("\nOutput files:")
print(summary_file)
print(detail_file)
