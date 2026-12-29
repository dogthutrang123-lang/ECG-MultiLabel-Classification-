import wfdb
import neurokit2 as nk
import numpy as np
from scipy.signal import find_peaks
from collections import Counter

record_path = "data/mitbih_test/100"

# 1. Đọc tín hiệu ECG và annotation
record = wfdb.rdrecord(record_path)
ann = wfdb.rdann(record_path, "atr")

fs = record.fs
ecg = record.p_signal[:, 0]  # MLII

# 2. Lấy annotation nhịp tim
beat_symbols = {"N", "A", "V"}
ref_peaks = np.array([
    sample
    for sample, symbol in zip(ann.sample, ann.symbol)
    if symbol in beat_symbols
])

# 3. Phát hiện R-peak bằng NeuroKit2
signals, info = nk.ecg_process(
    ecg,
    sampling_rate=fs
)

detected_peaks = np.asarray(info["ECG_R_Peaks"])

# 4. Ghép một-một trong phạm vi 150 ms
tolerance = round(0.150 * fs)
candidates = []

for i, ref in enumerate(ref_peaks):
    for j, detected in enumerate(detected_peaks):
        error = abs(int(ref) - int(detected))
        if error <= tolerance:
            candidates.append((error, i, j))

matched_ref = set()
matched_detected = set()

for error, i, j in sorted(candidates):
    if i not in matched_ref and j not in matched_detected:
        matched_ref.add(i)
        matched_detected.add(j)

TP = len(matched_ref)
FP = len(detected_peaks) - TP
FN = len(ref_peaks) - TP

sensitivity = TP / (TP + FN) if TP + FN else 0
positive_predictivity = TP / (TP + FP) if TP + FP else 0
f1 = (
    2 * sensitivity * positive_predictivity /
    (sensitivity + positive_predictivity)
    if sensitivity + positive_predictivity else 0
)

# 5. Báo cáo
print("\n===== MIT-BIH RECORD 100 =====")
print("Sampling rate:", fs)
print("Reference beats:", len(ref_peaks))
print("Detected R-peaks:", len(detected_peaks))
print("Tolerance:", tolerance, "samples (150 ms)")
print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Positive Predictivity: {positive_predictivity:.4f}")
print(f"F1-score: {f1:.4f}")

print("\nReference symbols:", Counter(
    symbol for symbol in ann.symbol if symbol in beat_symbols
))
