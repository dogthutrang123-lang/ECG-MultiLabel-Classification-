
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
WINDOW_SEC = 0.30

BASE = Path("outputs") / "quality_audit" / "rpeak_diagnostic_v1"
DETAILS = (
    BASE / "full_polarity_audit" / "peak_matching"
    / "peak_matching_details.csv"
)
OUT = BASE / "full_polarity_audit" / "inverted_only_zoom"
OUT.mkdir(parents=True, exist_ok=True)


def detect_peaks(signal):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = nk.ecg_peaks(
            signal,
            sampling_rate=FS,
            method="neurokit",
        )

    peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    return np.unique(peaks[(peaks >= 0) & (peaks < len(signal))])


def main():
    if not DETAILS.exists():
        raise FileNotFoundError(f"Missing file: {DETAILS}")

    details = pd.read_csv(DETAILS)
    selected = details[
        details["classification"] == "inverted_only"
    ].copy()

    print(f"Found {len(selected)} inverted-only peaks.")

    print("Loading PTB-XL metadata...")
    db, scp = load_metadata(ROOT)
    df = build_table(
        db,
        scp,
        mode="diagnostic",
        labels=DIAGNOSTIC_LABELS,
    )

    if "ecg_id" not in df.columns:
        df = df.reset_index()

    indexed = df.set_index("ecg_id", drop=False)

    summary = []
    cache = {}

    half_window = int(WINDOW_SEC * FS)

    for _, item in selected.iterrows():
        ecg_id = int(item["ecg_id"])
        peak = int(item["inverted_peak_sample"])

        print(f"Visualizing ECG {ecg_id}, sample {peak}...")

        if ecg_id not in cache:
            row = indexed.loc[ecg_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]

            x = _load_or_create_cached_ecg(
                row, ROOT, FS, FILTER_CONFIG
            )
            lead_ii = np.asarray(x[:, 1], dtype=float)

            original_peaks = detect_peaks(lead_ii)
            inverted_peaks = detect_peaks(-lead_ii)

            cache[ecg_id] = (
                lead_ii,
                original_peaks,
                inverted_peaks,
            )

        lead_ii, original_peaks, inverted_peaks = cache[ecg_id]

        start = max(0, peak - half_window)
        end = min(len(lead_ii), peak + half_window + 1)

        local_time = np.arange(start, end) / FS
        local_signal = lead_ii[start:end]

        local_original = original_peaks[
            (original_peaks >= start) & (original_peaks < end)
        ]
        local_inverted = inverted_peaks[
            (inverted_peaks >= start) & (inverted_peaks < end)
        ]

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            local_time,
            local_signal,
            color="black",
            linewidth=1.2,
            label="Original Lead II",
        )

        if len(local_original):
            ax.scatter(
                local_original / FS,
                lead_ii[local_original],
                color="red",
                marker="o",
                s=75,
                label="Original detections",
                zorder=4,
            )

        if len(local_inverted):
            ax.scatter(
                local_inverted / FS,
                lead_ii[local_inverted],
                color="blue",
                marker="x",
                s=90,
                label="Inverted detections",
                zorder=5,
            )

        ax.axvline(
            peak / FS,
            color="blue",
            linestyle="--",
            alpha=0.7,
            label="Selected inverted-only peak",
        )

        ax.set_title(
            f"ECG {ecg_id} | Inverted-only peak at sample {peak}"
        )
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()

        output = OUT / f"ecg_{ecg_id}_sample_{peak}_zoom.png"
        fig.savefig(output, dpi=180)
        plt.close(fig)

        summary.append({
            "ecg_id": ecg_id,
            "inverted_peak_sample": peak,
            "window_start_sample": start,
            "window_end_sample": end,
            "original_peaks_in_window": len(local_original),
            "inverted_peaks_in_window": len(local_inverted),
            "image_file": output.name,
        })

        print(f"  Saved: {output}")

    summary_path = OUT / "inverted_only_zoom_summary.csv"
    pd.DataFrame(summary).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nVisualization completed.")
    print(f"Total images: {len(summary)}")
    print(f"Output folder: {OUT.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
