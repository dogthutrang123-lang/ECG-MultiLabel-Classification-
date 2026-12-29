"""
Audit R-peak extraction for PTB-XL Diagnostic RF V1.
Run from project root:
    .\.venv\Scripts\python.exe .\audit_rf_rpeak_quality.py

Uses the project's official split and existing ECG preprocessing/cache.
Does not modify src/models.py or src/features.py.
"""
from pathlib import Path
import warnings
import pandas as pd
import sys

from src import ecg_signal_processing
sys.modules["src.signal"] = ecg_signal_processing

from src.data import load_metadata, build_table, DIAGNOSTIC_LABELS, split_table
from src.models import _load_or_create_cached_ecg, FILTER_CONFIG
from src.features import _extract_rhythm_features

ROOT = Path("data")
FS = 100
OUT = Path("outputs") / "quality_audit" / "rpeak_diagnostic_v1"
OUT.mkdir(parents=True, exist_ok=True)


def audit_one(row):
    result = {
        "r_peak_count": None, "rr_mean_sec": None, "rr_std_sec": None,
        "rpeak_status": "unknown", "rpeak_warning": "",
        "error_type": "", "error_message": "",
    }
    try:
        x = _load_or_create_cached_ecg(row, ROOT, FS, FILTER_CONFIG)
        # PTB-XL lead order is validated by read_ecg; Lead II is column 1.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            features = _extract_rhythm_features(x[:, 1], FS)

        result["r_peak_count"] = int(round(float(features[0])))
        result["rr_mean_sec"] = float(features[1])
        result["rr_std_sec"] = float(features[2])
        messages = [
            str(w.message) for w in caught
            if issubclass(w.category, RuntimeWarning)
        ]
        if messages:
            result["rpeak_status"] = "exception_fallback"
            result["rpeak_warning"] = " | ".join(messages)
        elif result["r_peak_count"] == 0:
            result["rpeak_status"] = "zero_peaks_no_warning"
        elif result["r_peak_count"] == 1:
            result["rpeak_status"] = "one_peak_no_rr_interval"
        else:
            result["rpeak_status"] = "two_or_more_peaks"
    except Exception as exc:
        result["rpeak_status"] = "ecg_load_or_preprocess_error"
        result["error_type"] = type(exc).__name__
        result["error_message"] = str(exc)
    return result


def main():
    print("Loading PTB-XL metadata...")
    db, scp = load_metadata(ROOT)
    print("Building Diagnostic dataset...")
    df = build_table(db, scp, mode="diagnostic", labels=DIAGNOSTIC_LABELS)
    print(f"Diagnostic records: {len(df):,}")

    splits = split_table(df)
    split_by_id = {}

    for name, part in splits.items():
        split_name = "validation" if name == "val" else name
        split_by_id.update({
            int(v): split_name
            for v in part["ecg_id"]
        })

    rows = []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        result = audit_one(row)
        labels = row.get("_labels", [])
        labels = set(labels) if isinstance(labels, (list, tuple, set)) else set()
        item = {
            "ecg_id": int(row["ecg_id"]),
            "patient_id": row["patient_id"],
            "strat_fold": int(row["strat_fold"]),
            "split": split_by_id[int(row["ecg_id"])],
            **result,
        }
        for label in DIAGNOSTIC_LABELS:
            item[label] = int(label in labels)
        rows.append(item)
        if i % 500 == 0 or i == len(df):
            print(f"Processed {i:,}/{len(df):,}")

    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "rpeak_audit_by_ecg.csv", index=False, encoding="utf-8-sig")

    split_summary = (
        detail.groupby(["split", "rpeak_status"]).size()
        .rename("n_ecg").reset_index()
    )
    split_sizes = detail["split"].value_counts()
    split_summary["percent_within_split"] = split_summary.apply(
        lambda r: 100 * r["n_ecg"] / split_sizes[r["split"]], axis=1
    )
    split_summary.to_csv(
        OUT / "rpeak_audit_by_split.csv", index=False, encoding="utf-8-sig"
    )

    label_rows = []
    for label in DIAGNOSTIC_LABELS:
        for polarity, mask in (
            ("positive", detail[label].eq(1)),
            ("negative", detail[label].eq(0)),
        ):
            subset = detail.loc[mask]
            counts = subset["rpeak_status"].value_counts()
            for status, count in counts.items():
                label_rows.append({
                    "label": label, "polarity": polarity,
                    "n_records_in_group": len(subset),
                    "rpeak_status": status, "n_ecg": int(count),
                    "percent_within_group": 100 * count / len(subset),
                })
    pd.DataFrame(label_rows).to_csv(
        OUT / "rpeak_audit_by_label.csv", index=False, encoding="utf-8-sig"
    )

    print("\n=== R-PEAK AUDIT SUMMARY ===")
    print(f"Total ECG audited: {len(detail):,}")
    print(detail["rpeak_status"].value_counts().to_string())
    print(f"\nOutput directory: {OUT.resolve()}")
    print("Created: rpeak_audit_by_ecg.csv")
    print("Created: rpeak_audit_by_split.csv")
    print("Created: rpeak_audit_by_label.csv")
    print(
        "\nNote: exception_fallback means the project's rhythm extractor "
        "issued RuntimeWarning and returned its fallback [0, 0, 0]. "
        "Zero peaks without warning and ECG load/preprocessing errors "
        "are reported separately."
    )


if __name__ == "__main__":
    main()
