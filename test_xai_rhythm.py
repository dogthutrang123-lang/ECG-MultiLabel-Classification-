import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from src.data import read_ecg
from src.predict import load_model
from src.xai import integrated_gradients


def main():
    project_root = Path(__file__).resolve().parent
    data_root = project_root / "data"

    # 1. Load ECG ID 9
    df = pd.read_csv(data_root / "ptbxl_database.csv")
    row = df.loc[df["ecg_id"] == 9]

    if row.empty:
        raise ValueError("ECG ID 9 not found.")

    x, fs = read_ecg(row.iloc[0], data_root, fs=100)

    print("ECG shape:", x.shape)
    print("Sampling frequency:", fs)

    # 2. Load CNN Rhythm
    model_folder = (
        project_root / "artifacts"
        / "cnn1d_20261208_152621_1abde5"
    )

    artifact = load_model(model_folder)

    print("Model type:", artifact["kind"])
    print("Labels:", artifact["labels"])

    # 3. Integrated Gradients for SR
    result = integrated_gradients(
        x=x,
        artifact=artifact,
        target_label="SR",
        steps=64,
    )

    # 4. Print results
    print("\n========== RHYTHM XAI RESULTS ==========")
    print("Target label:", result["label"])
    print("Probability:", result["probability"])
    print("Threshold:", result["threshold"])
    print("Predicted:", result["predicted"])

    print("\nLead importance:")

    for lead, value in sorted(
        result["lead_importance"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"{lead:>4}: {value:.8f}")

    print("\nAttribution sum:", result["attribution_sum"])
    print("Logit difference:", result["logit_difference"])
    print("Completeness delta:", result["completeness_delta"])

    # 5. Draw charts
    attribution = result["attributions"]
    lead_importance = result["lead_importance"]
    time_importance = result["time_importance"]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 12),
        constrained_layout=True,
    )

    # Lead importance
    names = list(lead_importance.keys())
    values = list(lead_importance.values())

    axes[0].barh(names, values)
    axes[0].invert_yaxis()
    axes[0].set_title("Lead Importance")
    axes[0].set_xlabel("Mean Absolute Attribution")

    # Attribution heatmap
    im = axes[1].imshow(
        attribution,
        aspect="auto",
        cmap="RdBu_r",
        interpolation="nearest",
        extent=[0, x.shape[0] / fs, 11.5, -0.5],
    )

    axes[1].set_yticks(range(12))
    axes[1].set_yticklabels([
        "I", "II", "III", "aVR", "aVL", "aVF",
        "V1", "V2", "V3", "V4", "V5", "V6",
    ])

    axes[1].set_title("Integrated Gradients Attribution Map")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("ECG Lead")

    fig.colorbar(im, ax=axes[1], label="Attribution")

    # Temporal importance
    time_axis = np.arange(len(time_importance)) / fs

    axes[2].plot(time_axis, time_importance)
    axes[2].set_title("Temporal Importance")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Mean Absolute Attribution")

    fig.suptitle(
        f"ECG ID 9 | CNN Rhythm | SR | "
        f"Probability={result['probability']:.4f}"
    )

    # 6. Save figure
    output_dir = project_root / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "xai_ecg9_rhythm_sr.png"

    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    print("\nSaved visualization:", output_path)

    plt.show()


if __name__ == "__main__":
    main()
