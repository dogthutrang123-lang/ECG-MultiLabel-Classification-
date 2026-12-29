"""
Diagnostic polarity comparison for six anomalous PTB-XL records.
Run from project root:
    .\.venv\Scripts\python.exe .\compare_rpeak_polarity.py

This is an audit only. It compares NeuroKit detection on Lead II and
its sign-inverted copy. It does not modify the RF pipeline or source files.
"""
from pathlib import Path
import sys
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd

from src import ecg_signal_processing
sys.modules["src.signal"] = ecg_signal_processing

from src.data import load_metadata, build_table, DIAGNOSTIC_LABELS
from src.models import _load_or_create_cached_ecg, FILTER_CONFIG

ROOT = Path("data")
FS = 100
ECG_IDS = [3166, 12217, 14451, 14576, 16345, 16657]
OUT = Path("outputs") / "quality_audit" / "rpeak_diagnostic_v1" / "polarity_check"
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
    rr = np.diff(peaks) / FS
    return peaks, rr, " | ".join(str(w.message) for w in caught)


def main():
    print("Loading PTB-XL metadata...")
    db, scp = load_metadata(ROOT)
    df = build_table(db, scp, mode="diagnostic", labels=DIAGNOSTIC_LABELS)
    if "ecg_id" not in df.columns:
        df = df.reset_index()
    indexed = df.set_index("ecg_id", drop=False)

    results = []
    for ecg_id in ECG_IDS:
        print(f"Checking ECG {ecg_id}...")
        row = indexed.loc[ecg_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        x = _load_or_create_cached_ecg(row, ROOT, FS, FILTER_CONFIG)
        lead_ii = np.asarray(x[:, 1], dtype=float)

        peaks_normal, rr_normal, warn_normal = detect(lead_ii)
        peaks_inverted, rr_inverted, warn_inverted = detect(-lead_ii)

        results.append({
            "ecg_id": ecg_id,
            "patient_id": row["patient_id"],
            "fold": int(row["strat_fold"]),
            "normal_polarity_peak_count": len(peaks_normal),
            "normal_polarity_rr_mean_sec": float(np.mean(rr_normal)) if len(rr_normal) else np.nan,
            "inverted_polarity_peak_count": len(peaks_inverted),
            "inverted_polarity_rr_mean_sec": float(np.mean(rr_inverted)) if len(rr_inverted) else np.nan,
            "normal_polarity_warnings": warn_normal,
            "inverted_polarity_warnings": warn_inverted,
            "normal_peak_positions_samples": ";".join(map(str, peaks_normal.tolist())),
            "inverted_peak_positions_samples": ";".join(map(str, peaks_inverted.tolist())),
        })
        print(
            f"  Original: {len(peaks_normal)} peaks | "
            f"Sign-inverted: {len(peaks_inverted)} peaks"
        )

    out_path = OUT / "rpeak_polarity_comparison.csv"
    pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8-sig")
    print("\nComparison complete.")
    print(f"Saved: {out_path.resolve()}")
    print("IMPORTANT: sign inversion is a diagnostic comparison only; "
          "it has NOT been applied to the RF training pipeline.")


if __name__ == "__main__":
    main()
