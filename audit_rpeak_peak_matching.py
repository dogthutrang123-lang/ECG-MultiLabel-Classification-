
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
MATCH_TOLERANCE_SEC = 0.15

BASE = Path("outputs") / "quality_audit" / "rpeak_diagnostic_v1"
INPUT = BASE / "full_polarity_audit" / "top10_rr_variability.csv"
OUT = BASE / "full_polarity_audit" / "peak_matching"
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


def match_peaks(original, inverted, tolerance_samples):
    """
    Greedy one-to-one matching.
    Each original peak can match at most one inverted peak.
    """
    pairs = []
    used_original = set()
    used_inverted = set()

    candidates = []

    for i, p1 in enumerate(original):
        for j, p2 in enumerate(inverted):
            distance = abs(int(p1) - int(p2))
            if distance <= tolerance_samples:
                candidates.append((distance, i, j))

    candidates.sort(key=lambda x: x[0])

    for distance, i, j in candidates:
        if i in used_original or j in used_inverted:
            continue

        used_original.add(i)
        used_inverted.add(j)

        pairs.append({
            "original_peak_sample": int(original[i]),
            "inverted_peak_sample": int(inverted[j]),
            "time_difference_sec": distance / FS,
        })

    original_only = [
        int(p) for i, p in enumerate(original)
        if i not in used_original
    ]

    inverted_only = [
        int(p) for j, p in enumerate(inverted)
        if j not in used_inverted
    ]

    return pairs, original_only, inverted_only


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT}")

    selected = pd.read_csv(INPUT)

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

    summaries = []
    details = []

    tolerance_samples = int(round(MATCH_TOLERANCE_SEC * FS))

    for _, item in selected.iterrows():
        ecg_id = int(item["ecg_id"])
        print(f"Checking ECG {ecg_id}...")

        row = indexed.loc[ecg_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        x = _load_or_create_cached_ecg(
            row, ROOT, FS, FILTER_CONFIG
        )
        lead_ii = np.asarray(x[:, 1], dtype=float)

        original = detect_peaks(lead_ii)
        inverted = detect_peaks(-lead_ii)

        pairs, original_only, inverted_only = match_peaks(
            original,
            inverted,
            tolerance_samples,
        )

        for pair in pairs:
            details.append({
                "ecg_id": ecg_id,
                "classification": "matched",
                **pair,
            })

        for peak in original_only:
            details.append({
                "ecg_id": ecg_id,
                "classification": "original_only",
                "original_peak_sample": peak,
                "inverted_peak_sample": np.nan,
                "time_difference_sec": np.nan,
            })

        for peak in inverted_only:
            details.append({
                "ecg_id": ecg_id,
                "classification": "inverted_only",
                "original_peak_sample": np.nan,
                "inverted_peak_sample": peak,
                "time_difference_sec": np.nan,
            })

        summaries.append({
            "ecg_id": ecg_id,
            "split": item["split"],
            "original_peak_count": len(original),
            "inverted_peak_count": len(inverted),
            "matched_count": len(pairs),
            "original_only_count": len(original_only),
            "inverted_only_count": len(inverted_only),
            "match_tolerance_sec": MATCH_TOLERANCE_SEC,
            "matched_pairs": len(pairs),
        })

        print(
            f"  Original={len(original)}, "
            f"Inverted={len(inverted)}, "
            f"Matched={len(pairs)}, "
            f"Original only={len(original_only)}, "
            f"Inverted only={len(inverted_only)}"
        )

    summary_path = OUT / "peak_matching_summary.csv"
    detail_path = OUT / "peak_matching_details.csv"

    pd.DataFrame(summaries).to_csv(
        summary_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(details).to_csv(
        detail_path, index=False, encoding="utf-8-sig"
    )

    print("\nPeak matching audit completed.")
    print(f"Summary: {summary_path.resolve()}")
    print(f"Details: {detail_path.resolve()}")
    print(
        "\nIMPORTANT: matching means temporal proximity only. "
        "It does not establish true R-peak accuracy."
    )


if __name__ == "__main__":
    main()
