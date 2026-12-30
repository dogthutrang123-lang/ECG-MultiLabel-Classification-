from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import load_metadata, build_table, split_table, read_ecg
from src.predict import load_model
from src.xai import integrated_gradients


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"

MAX_PER_LABEL = 5
IG_STEPS = 256
RANDOM_STATE = 42

MODELS = {
    "diagnostic": {
        "mode": "diagnostic",
        "folder": PROJECT_ROOT / "artifacts" / "cnn1d_20261208_120446_86d9ed",
    },
    "rhythm": {
        "mode": "rhythm",
        "folder": PROJECT_ROOT / "artifacts" / "cnn1d_20261208_152621_1abde5",
    },
}


LEAD_NAMES = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def analyze_model(task_name, config, db, scp):

    print("\n" + "=" * 60)
    print(f"CNN XAI BATCH: {task_name.upper()}")
    print("=" * 60)

    model_folder = config["folder"]

    artifact = load_model(model_folder)

    if artifact.get("kind") != "cnn":
        raise ValueError(f"{task_name}: model is not CNN.")

    labels = list(artifact["labels"])
    fs = int(artifact["fs"])

    print("Model:", model_folder.name)
    print("Sampling frequency:", fs)
    print("Labels:", labels)

    # Build the same task-specific dataset and official Test split.
    table = build_table(
        db,
        scp,
        mode=config["mode"],
        labels=labels,
    )

    splits = split_table(table)
    test_df = splits["test"].reset_index(drop=True)

    print("Total Test records:", len(test_df))

    output_dir = (
        PROJECT_ROOT
        / "artifacts"
        / "xai_batch"
        / f"cnn_{task_name}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_results = []
    lead_records = []
    temporal_by_label = {}

    rng = np.random.default_rng(RANDOM_STATE)

    for label in labels:

        # Select ECGs whose ground-truth labels contain this label.
        mask = test_df["_labels"].apply(
            lambda values: label in values
        )

        positive_df = test_df.loc[mask]

        if positive_df.empty:
            print(f"\n{label}: no positive Test records. Skipped.")
            continue

        n_selected = min(MAX_PER_LABEL, len(positive_df))

        selected = positive_df.sample(
            n=n_selected,
            random_state=RANDOM_STATE,
        )

        print(
            f"\nLabel {label}: "
            f"{len(positive_df)} positive Test records; "
            f"analyzing {n_selected}."
        )

        lead_values = []
        time_values = []

        for index, (_, row) in enumerate(selected.iterrows()):

            x, actual_fs = read_ecg(
                row,
                str(DATA_ROOT),
                fs=fs,
            )

            if actual_fs != fs:
                raise ValueError(
                    f"ECG {row['ecg_id']}: sampling frequency mismatch."
                )

            result = integrated_gradients(
                x=x,
                artifact=artifact,
                target_label=label,
                steps=IG_STEPS,
            )

            lead_values.append(
                [result["lead_importance"][name] for name in LEAD_NAMES]
            )

            time_values.append(
                np.asarray(result["time_importance"], dtype=np.float64)
            )

            sample_results.append({
                "task": task_name,
                "label": label,
                "ecg_id": int(row["ecg_id"]),
                "probability": result["probability"],
                "threshold": result["threshold"],
                "predicted": result["predicted"],
                "completeness_delta": result["completeness_delta"],
                "steps": result["steps"],
            })

            print(
                f"  ECG {row['ecg_id']}: "
                f"{index + 1}/{n_selected}, "
                f"probability={result['probability']:.4f}, "
                f"predicted={result['predicted']}, "
                f"delta={result['completeness_delta']:.6f}"
            )

        lead_values = np.asarray(lead_values, dtype=np.float64)
        time_values = np.asarray(time_values, dtype=np.float64)

        if lead_values.shape != (n_selected, 12):
            raise ValueError(f"Invalid lead importance shape for {label}.")

        if time_values.ndim != 2:
            raise ValueError(f"Invalid temporal importance shape for {label}.")

        # Mean and standard deviation across ECG records.
        mean_lead = np.mean(lead_values, axis=0)
        std_lead = np.std(lead_values, axis=0, ddof=1) if n_selected > 1 else np.zeros(12)

        for j, lead in enumerate(LEAD_NAMES):
            lead_records.append({
                "label": label,
                "lead": lead,
                "mean_importance": float(mean_lead[j]),
                "std_importance": float(std_lead[j]),
                "n_ecg": n_selected,
            })

        temporal_by_label[label] = np.mean(time_values, axis=0)

    if not sample_results:
        raise ValueError(f"No ECG records were analyzed for {task_name}.")

    # Save sample-level results.
    sample_df = pd.DataFrame(sample_results)

    sample_path = output_dir / "ig_sample_results.csv"
    sample_df.to_csv(
        sample_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Save aggregated lead importance.
    lead_df = pd.DataFrame(lead_records)

    lead_path = output_dir / "ig_lead_importance.csv"
    lead_df.to_csv(
        lead_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Create label x lead importance matrix.
    heatmap_df = lead_df.pivot(
        index="label",
        columns="lead",
        values="mean_importance",
    )

    heatmap_df = heatmap_df.reindex(
        index=[label for label in labels if label in heatmap_df.index],
        columns=LEAD_NAMES,
    )

    plt.figure(figsize=(13, max(4, len(heatmap_df) * 0.65)))

    plt.imshow(
        heatmap_df.to_numpy(),
        aspect="auto",
        interpolation="nearest",
    )

    plt.xticks(range(len(LEAD_NAMES)), LEAD_NAMES)
    plt.yticks(range(len(heatmap_df.index)), heatmap_df.index)

    plt.colorbar(label="Mean Absolute Attribution")
    plt.xlabel("ECG Lead")
    plt.ylabel("Target Label")
    plt.title(f"CNN {task_name.title()} - IG Lead Importance")

    plt.tight_layout()

    heatmap_path = output_dir / "ig_lead_heatmap.png"
    plt.savefig(heatmap_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Save mean temporal importance.
    temporal_rows = []

    for label, values in temporal_by_label.items():

        for sample_index, value in enumerate(values):
            temporal_rows.append({
                "label": label,
                "sample_index": sample_index,
                "time_seconds": sample_index / fs,
                "mean_abs_attribution": float(value),
            })

    temporal_df = pd.DataFrame(temporal_rows)

    temporal_path = output_dir / "ig_temporal_importance.csv"
    temporal_df.to_csv(
        temporal_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== SUMMARY ==========")
    print("Analyzed ECG records:", len(sample_df))
    print("Analyzed labels:", sample_df["label"].nunique())

    print("\nMean completeness delta:")
    print(
        sample_df.groupby("label")["completeness_delta"]
        .mean()
        .to_string()
    )

    print("\nSaved:")
    print(sample_path)
    print(lead_path)
    print(heatmap_path)
    print(temporal_path)

    return sample_df, lead_df


def main():

    print("Loading PTB-XL metadata...")

    db, scp = load_metadata(str(DATA_ROOT))

    all_samples = []

    for task_name, config in MODELS.items():

        sample_df, lead_df = analyze_model(
            task_name,
            config,
            db,
            scp,
        )

        all_samples.append(sample_df)

    combined = pd.concat(
        all_samples,
        ignore_index=True,
    )

    combined_path = (
        PROJECT_ROOT
        / "artifacts"
        / "xai_batch"
        / "cnn_all_sample_results.csv"
    )

    combined_path.parent.mkdir(parents=True, exist_ok=True)

    combined.to_csv(
        combined_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========================================")
    print("CNN BATCH XAI COMPLETED")
    print("Combined results:", combined_path)
    print("========================================")


if __name__ == "__main__":
    main()
