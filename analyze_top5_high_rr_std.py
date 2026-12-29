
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
INPUT = BASE / "full_polarity_audit" / "high_rr_std_records.csv"

OUT = BASE / "full_polarity_audit" / "top5_high_rr_std_analysis"
ZOOM_OUT = OUT / "zoom"
OUT.mkdir(parents=True, exist_ok=True)
ZOOM_OUT.mkdir(parents=True, exist_ok=True)

TOP_N = 5
MATCH_TOLERANCE_SAMPLES = 15
ZOOM_RADIUS_SECONDS = 0.6

# Chỉ phân tích Train để tránh dùng Test trong quá trình nghiên cứu.
TARGET_SPLIT = "train"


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


def match_peaks(original, inverted, tolerance):
    """Ghép peak theo khoảng cách thời gian, mỗi peak chỉ ghép một lần."""
    candidates = []

    for oi, op in enumerate(original):
        for ii, ip in enumerate(inverted):
            distance = abs(int(op) - int(ip))
            if distance <= tolerance:
                candidates.append((distance, oi, ii))

    candidates.sort()

    used_original = set()
    used_inverted = set()
    matches = []

    for distance, oi, ii in candidates:
        if oi in used_original or ii in used_inverted:
            continue

        used_original.add(oi)
        used_inverted.add(ii)
        matches.append((int(original[oi]), int(inverted[ii]), distance))

    original_only = [
        int(p) for i, p in enumerate(original)
        if i not in used_original
    ]

    inverted_only = [
        int(p) for i, p in enumerate(inverted)
        if i not in used_inverted
    ]

    return matches, original_only, inverted_only


def calculate_rr(peaks):
    if len(peaks) < 2:
        return np.array([], dtype=float)

    return np.diff(peaks) / FS


def save_zoom_plot(signal, original, inverted, ecg_id, peak):
    radius = int(ZOOM_RADIUS_SECONDS * FS)
    start = max(0, peak - radius)
    end = min(len(signal), peak + radius + 1)

    time = np.arange(start, end) / FS

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time, signal[start:end], color="black", linewidth=1)

    local_original = original[
        (original >= start) & (original < end)
    ]
    local_inverted = inverted[
        (inverted >= start) & (inverted < end)
    ]

    if len(local_original):
        ax.scatter(
            local_original / FS,
            signal[local_original],
            color="red",
            marker="o",
            s=65,
            label="Original detections",
            zorder=3,
        )

    if len(local_inverted):
        ax.scatter(
            local_inverted / FS,
            signal[local_inverted],
            color="blue",
            marker="x",
            s=75,
            label="Inverted detections mapped to original",
            zorder=4,
        )

    ax.axvline(peak / FS, color="green", linestyle="--",
               alpha=0.7, label="Inverted-only peak")

    ax.set_title(f"ECG {ecg_id} | Inverted-only peak at {peak / FS:.2f}s")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()

    output = ZOOM_OUT / f"ecg_{ecg_id}_zoom_sample_{peak}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    selected = pd.read_csv(INPUT)

    selected = selected[
        selected["split"].astype(str).str.lower() == TARGET_SPLIT
    ].copy()

    selected["inverted_rr_std_sec"] = pd.to_numeric(
        selected["inverted_rr_std_sec"], errors="coerce"
    )

    selected = selected.sort_values(
        "inverted_rr_std_sec", ascending=False
    ).head(TOP_N)

    if len(selected) == 0:
        raise RuntimeError("Không tìm thấy ECG Train phù hợp.")

    print("Selected ECG IDs:", selected["ecg_id"].tolist())

    db, scp = load_metadata(ROOT)
    df = build_table(
        db, scp,
        mode="diagnostic",
        labels=DIAGNOSTIC_LABELS,
    )

    if "ecg_id" not in df.columns:
        df = df.reset_index()

    indexed = df.set_index("ecg_id", drop=False)

    summary_rows = []
    peak_rows = []

    for _, item in selected.iterrows():
        ecg_id = int(item["ecg_id"])
        print(f"\nAnalyzing ECG {ecg_id}...")

        row = indexed.loc[ecg_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        x = _load_or_create_cached_ecg(
            row, ROOT, FS, FILTER_CONFIG
        )

        lead_ii = np.asarray(x[:, 1], dtype=float)

        peaks_original = detect(lead_ii)
        peaks_inverted = detect(-lead_ii)

        matches, original_only, inverted_only = match_peaks(
            peaks_original,
            peaks_inverted,
            MATCH_TOLERANCE_SAMPLES,
        )

        rr_original = calculate_rr(peaks_original)
        rr_inverted = calculate_rr(peaks_inverted)

        time = np.arange(len(lead_ii)) / FS

        # Hình tổng quan
        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(
            time, lead_ii,
            color="black",
            linewidth=0.8,
            label="Original Lead II",
        )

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
                label="Inverted detections mapped to original",
                zorder=4,
            )

        ax.set_title(
            f"ECG {ecg_id} | Original: {len(peaks_original)} | "
            f"Inverted: {len(peaks_inverted)} | "
            f"Matched: {len(matches)}"
        )
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()

        output = OUT / f"ecg_{ecg_id}_overview.png"
        fig.savefig(output, dpi=160)
        plt.close(fig)

        # Hình phóng to peak chỉ xuất hiện khi đảo dấu
        for peak in inverted_only:
            save_zoom_plot(
                lead_ii,
                peaks_original,
                peaks_inverted,
                ecg_id,
                peak,
            )

        # Thống kê từng ECG
        summary_rows.append({
            "ecg_id": ecg_id,
            "split": TARGET_SPLIT,
            "original_peak_count": len(peaks_original),
            "inverted_peak_count": len(peaks_inverted),
            "matched_peak_count": len(matches),
            "original_only_count": len(original_only),
            "inverted_only_count": len(inverted_only),
            "original_rr_mean_sec": (
                float(np.mean(rr_original)) if len(rr_original) else np.nan
            ),
            "inverted_rr_mean_sec": (
                float(np.mean(rr_inverted)) if len(rr_inverted) else np.nan
            ),
            "inverted_rr_std_sec": (
                float(np.std(rr_inverted, ddof=1))
                if len(rr_inverted) > 1 else np.nan
            ),
        })

        for peak in peaks_original:
            peak_rows.append({
                "ecg_id": ecg_id,
                "polarity": "original",
                "sample": int(peak),
                "time_sec": float(peak / FS),
            })

        for peak in peaks_inverted:
            peak_rows.append({
                "ecg_id": ecg_id,
                "polarity": "inverted",
                "sample": int(peak),
                "time_sec": float(peak / FS),
            })

        print(
            f"  Original={len(peaks_original)}, "
            f"Inverted={len(peaks_inverted)}, "
            f"Matched={len(matches)}, "
            f"Inverted-only={len(inverted_only)}"
        )

    pd.DataFrame(summary_rows).to_csv(
        OUT / "top5_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(peak_rows).to_csv(
        OUT / "top5_peak_positions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nAnalysis completed.")
    print("Output folder:", OUT.resolve())
    print("Zoom folder:", ZOOM_OUT.resolve())


if __name__ == "__main__":
    main()
