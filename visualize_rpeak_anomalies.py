"""
Visualize R-peak detection for six anomalous PTB-XL ECG records.
Run from the project root:
    .\.venv\Scripts\python.exe .\visualize_rpeak_anomalies.py
"""
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd

# Compatibility alias for this project's module naming.
from src import ecg_signal_processing
sys.modules["src.signal"] = ecg_signal_processing

from src.data import load_metadata, build_table, DIAGNOSTIC_LABELS
from src.models import _load_or_create_cached_ecg, FILTER_CONFIG
from src.features import _extract_rhythm_features

ROOT = Path("data")
FS = 100
ECG_IDS = [3166, 12217, 14451, 14576, 16345, 16657]
OUT = Path("outputs") / "quality_audit" / "rpeak_diagnostic_v1" / "anomaly_plots"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading PTB-XL metadata...")
    db, scp = load_metadata(ROOT)
    df = build_table(db, scp, mode="diagnostic", labels=DIAGNOSTIC_LABELS)
    if "ecg_id" not in df.columns:
        df = df.reset_index()

    indexed = df.set_index("ecg_id", drop=False)
    summary_rows = []

    for ecg_id in ECG_IDS:
        print(f"Processing ECG {ecg_id}...")
        if ecg_id not in indexed.index:
            print(f"  SKIP: ECG {ecg_id} not found in Diagnostic table.")
            continue

        row = indexed.loc[ecg_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        try:
            x = _load_or_create_cached_ecg(row, ROOT, FS, FILTER_CONFIG)
            lead_ii = np.asarray(x[:, 1], dtype=float)

            # Same production feature function; retrieve peak positions
            # with the identical NeuroKit detector configuration.
            rhythm_features = _extract_rhythm_features(lead_ii, FS)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _, info = nk.ecg_peaks(
                    lead_ii,
                    sampling_rate=FS,
                    method="neurokit",
                )

            peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
            peaks = peaks[(peaks >= 0) & (peaks < len(lead_ii))]
            time = np.arange(len(lead_ii)) / FS

            fig, ax = plt.subplots(figsize=(16, 5))
            ax.plot(time, lead_ii, linewidth=0.8, label="Lead II (preprocessed)")
            if len(peaks):
                ax.scatter(
                    time[peaks], lead_ii[peaks], marker="x", s=65,
                    linewidths=2, label=f"Detected R-peaks (n={len(peaks)})",
                    zorder=3,
                )
            ax.set_title(
                f"ECG {ecg_id} | patient={row['patient_id']} | "
                f"fold={row['strat_fold']} | detected R-peaks={len(peaks)}"
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper right")
            fig.tight_layout()

            image_path = OUT / f"ecg_{ecg_id}_lead_II.png"
            fig.savefig(image_path, dpi=160)
            plt.close(fig)

            labels = row.get("_labels", [])
            labels = sorted(labels) if isinstance(labels, (list, tuple, set)) else []
            summary_rows.append({
                "ecg_id": ecg_id,
                "patient_id": row["patient_id"],
                "strat_fold": row["strat_fold"],
                "labels": ";".join(labels),
                "r_peak_count_from_feature_function": rhythm_features[0],
                "rr_mean_sec": rhythm_features[1],
                "rr_std_sec": rhythm_features[2],
                "r_peak_count_from_detector": len(peaks),
                "detector_warnings": " | ".join(str(w.message) for w in caught),
                "plot_file": str(image_path),
            })
            print(f"  Saved: {image_path}")

        except Exception as exc:
            summary_rows.append({
                "ecg_id": ecg_id,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            })
            print(f"  ERROR: {type(exc).__name__}: {exc}")

    summary_path = OUT / "rpeak_anomaly_visualization_summary.csv"
    pd.DataFrame(summary_rows).to_csv(
        summary_path, index=False, encoding="utf-8-sig"
    )
    print("\nVisualization complete.")
    print(f"Output directory: {OUT.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
