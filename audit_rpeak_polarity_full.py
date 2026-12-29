"""
Full-dataset polarity audit for PTB-XL Diagnostic RF V1.
Run from project root:
    .\.venv\Scripts\python.exe .\audit_rpeak_polarity_full.py

Compares NeuroKit R-peak detection on preprocessed Lead II and its sign
inversion for all Diagnostic ECGs. Audit only: does not modify the RF pipeline.
"""
from pathlib import Path
import sys
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd

from src import ecg_signal_processing
sys.modules["src.signal"] = ecg_signal_processing

from src.data import (
    load_metadata, build_table, DIAGNOSTIC_LABELS, split_table
)
from src.models import _load_or_create_cached_ecg, FILTER_CONFIG

ROOT = Path("data")
FS = 100
OUT = Path("outputs") / "quality_audit" / "rpeak_diagnostic_v1" / "full_polarity_audit"
OUT.mkdir(parents=True, exist_ok=True)


def detect(signal):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, info = nk.ecg_peaks(
            signal,
            sampling_rate=FS,
            method="neurokit",
        )
    peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    peaks = peaks[(peaks >= 0) & (peaks < len(signal))]
    rr = np.diff(peaks).astype(float) / FS
    return peaks, rr, " | ".join(str(w.message) for w in caught)


def summarize(prefix, peaks, rr):
    return {
        f"{prefix}_peak_count": int(len(peaks)),
        f"{prefix}_rr_interval_count": int(len(rr)),
        f"{prefix}_rr_mean_sec": float(np.mean(rr)) if len(rr) else np.nan,
        f"{prefix}_rr_median_sec": float(np.median(rr)) if len(rr) else np.nan,
        f"{prefix}_rr_std_sec": float(np.std(rr)) if len(rr) else np.nan,
    }


def main():
    print("Loading PTB-XL metadata...")
    db, scp = load_metadata(ROOT)
    print("Building Diagnostic dataset...")
    df = build_table(db, scp, mode="diagnostic", labels=DIAGNOSTIC_LABELS)
    if "ecg_id" not in df.columns:
        df = df.reset_index()
    print(f"Diagnostic records: {len(df):,}")

    splits = split_table(df)
    split_by_id = {}
    for name, part in splits.items():
        split_name = "validation" if name == "val" else name
        split_by_id.update({int(v): split_name for v in part["ecg_id"]})

    rows = []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        ecg_id = int(row["ecg_id"])
        item = {
            "ecg_id": ecg_id,
            "patient_id": row["patient_id"],
            "strat_fold": int(row["strat_fold"]),
            "split": split_by_id[ecg_id],
        }
        labels = row.get("_labels", [])
        labels = set(labels) if isinstance(labels, (list, tuple, set)) else set()
        for label in DIAGNOSTIC_LABELS:
            item[label] = int(label in labels)

        try:
            x = _load_or_create_cached_ecg(row, ROOT, FS, FILTER_CONFIG)
            lead_ii = np.asarray(x[:, 1], dtype=float)
            p0, rr0, w0 = detect(lead_ii)
            p1, rr1, w1 = detect(-lead_ii)

            item.update(summarize("original", p0, rr0))
            item.update(summarize("inverted", p1, rr1))
            item["original_warning"] = w0
            item["inverted_warning"] = w1

            if len(p1) > len(p0):
                item["polarity_result"] = "inverted_more_peaks"
            elif len(p0) > len(p1):
                item["polarity_result"] = "original_more_peaks"
            else:
                item["polarity_result"] = "same_peak_count"

        except Exception as exc:
            item["polarity_result"] = "ecg_load_or_detection_error"
            item["error_type"] = type(exc).__name__
            item["error_message"] = str(exc)

        rows.append(item)
        if i % 500 == 0 or i == len(df):
            print(f"Processed {i:,}/{len(df):,}")

    detail = pd.DataFrame(rows)
    detail_path = OUT / "rpeak_polarity_by_ecg.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

    summary = (
        detail.groupby(["split", "polarity_result"], dropna=False)
        .size().rename("n_ecg").reset_index()
    )
    summary_path = OUT / "rpeak_polarity_by_split.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    label_rows = []
    for label in DIAGNOSTIC_LABELS:
        for polarity, mask in (
            ("positive", detail[label].eq(1)),
            ("negative", detail[label].eq(0)),
        ):
            subset = detail.loc[mask]
            counts = subset["polarity_result"].value_counts()
            for result, count in counts.items():
                label_rows.append({
                    "label": label,
                    "polarity": polarity,
                    "n_records": len(subset),
                    "polarity_result": result,
                    "n_ecg": int(count),
                    "percent": 100.0 * count / len(subset) if len(subset) else np.nan,
                })
    label_path = OUT / "rpeak_polarity_by_label.csv"
    pd.DataFrame(label_rows).to_csv(
        label_path, index=False, encoding="utf-8-sig"
    )

    valid = detail[detail["polarity_result"] != "ecg_load_or_detection_error"]
    print("\n=== FULL DATASET POLARITY AUDIT ===")
    print(f"Total ECG: {len(detail):,}")
    print("Polarity result counts:")
    print(detail["polarity_result"].value_counts(dropna=False).to_string())
    print("\nPeak-count comparison:")
    print(
        valid[["original_peak_count", "inverted_peak_count"]]
        .describe().round(3).to_string()
    )
    print(f"\nOutput directory: {OUT.resolve()}")
    print(f"Created: {detail_path.name}")
    print(f"Created: {summary_path.name}")
    print(f"Created: {label_path.name}")
    print("\nNOTE: This is a diagnostic comparison only. "
          "No polarity correction has been applied to RF features or training.")


if __name__ == "__main__":
    main()
