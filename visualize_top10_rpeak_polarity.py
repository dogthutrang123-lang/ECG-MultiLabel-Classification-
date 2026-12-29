from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd

from src import ecg_signal_processing
sys.modules["src.signal"] = ecg_signal_processing

from src.data import load_metadata, build_table, DIAGNOSTIC_LABELS
from src.models import _load_or_create_cached_ecg, FILTER_CONFIG

ROOT = Path("data")
FS = 100

BASE = Path("outputs") / "quality_audit" / "rpeak_diagnostic_v1"
INPUT = BASE / "full_polarity_audit" / "top10_rr_variability.csv"
OUT = BASE / "full_polarity_audit" / "top10_visualizations"
OUT.mkdir(parents=True, exist_ok=True)


def detect(signal):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = nk.ecg_peaks(
            signal,
            sampling_rate=FS,
            method="neurokit",
        )

    peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    return peaks[(peaks >= 0) & (peaks < len(signal))]


def main():
    selected = pd.read_csv(INPUT)
    db, scp = load_metadata(ROOT)
    df = build_table(db, scp, mode="diagnostic", labels=DIAGNOSTIC_LABELS)

    if "ecg_id" not in df.columns:
        df = df.reset_index()

    indexed = df.set_index("ecg_id", drop=False)

    for _, item in selected.iterrows():
        ecg_id = int(item["ecg_id"])
        print(f"Visualizing ECG {ecg_id}...")

        row = indexed.loc[ecg_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        x = _load_or_create_cached_ecg(row, ROOT, FS, FILTER_CONFIG)
        lead_ii = np.asarray(x[:, 1], dtype=float)

        peaks_original = detect(lead_ii)
        peaks_inverted = detect(-lead_ii)

        time = np.arange(len(lead_ii)) / FS

        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(time, lead_ii, color="black", linewidth=0.8,
                label="Original Lead II")

        if len(peaks_original):
            ax.scatter(
                time[peaks_original],
                lead_ii[peaks_original],
                color="red",
                marker="o",
                s=55,
                label="Original detections",
                zorder=3,
            )

        if len(peaks_inverted):
            ax.scatter(
                time[peaks_inverted],
                lead_ii[peaks_inverted],
                color="blue",
                marker="x",
                s=65,
                label="Detections on inverted signal (mapped to original)",
                zorder=4,
            )

        ax.set_title(
            f"ECG {ecg_id} | Original: {len(peaks_original)} peaks | "
            f"Inverted: {len(peaks_inverted)} peaks"
        )
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()

        output = OUT / f"ecg_{ecg_id}_polarity_comparison.png"
        fig.savefig(output, dpi=160)
        plt.close(fig)

        print(f"  Saved: {output}")

    print("\nCompleted.")
    print(f"Images folder: {OUT.resolve()}")


if __name__ == "__main__":
    main()