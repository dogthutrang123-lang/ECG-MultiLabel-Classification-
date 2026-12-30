from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_metadata, build_table, split_table, read_ecg
from src.predict import load_model
from src.xai import integrated_gradients


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"

STEPS_LIST = [64, 128, 256]

MODELS = {
    "diagnostic": {
        "mode": "diagnostic",
        "folder": ROOT / "artifacts" / "cnn1d_20261208_120446_86d9ed",
        "ecg_ids": {
            "NORM": 10215,
            "MI": 7700,
            "STTC": 20776,
            "CD": 19848,
            "HYP": 20211,
        },
    },
    "rhythm": {
        "mode": "rhythm",
        "folder": ROOT / "artifacts" / "cnn1d_20261208_152621_1abde5",
        "ecg_ids": {
            "SR": 16010,
            "AFIB": 11755,
            "STACH": 7621,
            "SARRH": 440,
            "SBRAD": 14167,
            "PACE": 7445,
            "SVARR": 19268,
            "BIGU": 4079,
            "AFLT": 336,
            "SVTAC": 336,
            "PSVT": 8461,
            "TRIGU": 16425,
        },
    },
}


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return np.nan

    return float(np.dot(a, b) / denominator)


def relative_completeness_error(result):
    denominator = abs(result["logit_difference"])

    if denominator < 1e-12:
        return np.nan

    return float(
        result["completeness_delta"] / denominator
    )


def main():

    print("\n========== IG CONVERGENCE TEST ==========")

    db, scp = load_metadata(str(DATA_ROOT))

    all_results = []

    for task_name, config in MODELS.items():

        print("\n" + "=" * 55)
        print("TASK:", task_name.upper())
        print("=" * 55)

        artifact = load_model(config["folder"])

        if artifact.get("kind") != "cnn":
            raise ValueError("Selected model is not CNN.")

        labels = list(artifact["labels"])
        fs = int(artifact["fs"])

        table = build_table(
            db,
            scp,
            mode=config["mode"],
            labels=labels,
        )

        test_df = split_table(table)["test"]

        for label, ecg_id in config["ecg_ids"].items():

            if label not in labels:
                raise ValueError(f"Unknown label: {label}")

            matched = test_df.loc[
                test_df["ecg_id"] == ecg_id
            ]

            if matched.empty:
                raise ValueError(
                    f"ECG {ecg_id} not found in {task_name} Test."
                )

            row = matched.iloc[0]

            x, actual_fs = read_ecg(
                row,
                str(DATA_ROOT),
                fs=fs,
            )

            if actual_fs != fs:
                raise ValueError("Sampling frequency mismatch.")

            print(f"\n{label} | ECG {ecg_id}")

            results_by_steps = {}

            for steps in STEPS_LIST:

                result = integrated_gradients(
                    x=x,
                    artifact=artifact,
                    target_label=label,
                    steps=steps,
                )

                results_by_steps[steps] = result

                print(
                    f"  Steps={steps:3d} | "
                    f"Probability={result['probability']:.6f} | "
                    f"Completeness Delta={result['completeness_delta']:.8f} | "
                    f"Relative Error={relative_completeness_error(result):.6%}"
                )

                all_results.append({
                    "task": task_name,
                    "label": label,
                    "ecg_id": ecg_id,
                    "steps": steps,
                    "probability": result["probability"],
                    "logit_difference": result["logit_difference"],
                    "attribution_sum": result["attribution_sum"],
                    "completeness_delta": result["completeness_delta"],
                    "relative_completeness_error": relative_completeness_error(result),
                })

            # Compare attribution maps at consecutive step counts.
            attr64 = results_by_steps[64]["attributions"]
            attr128 = results_by_steps[128]["attributions"]
            attr256 = results_by_steps[256]["attributions"]

            comparisons = [
                (64, 128, attr64, attr128),
                (128, 256, attr128, attr256),
            ]

            for step_a, step_b, attr_a, attr_b in comparisons:

                cosine = cosine_similarity(attr_a, attr_b)

                scale = max(
                    float(np.mean(np.abs(attr_b))),
                    1e-12
                )

                relative_mae = float(
                    np.mean(np.abs(attr_a - attr_b)) / scale
                )

                print(
                    f"  Attribution {step_a} vs {step_b}: "
                    f"Cosine Similarity={cosine:.8f}, "
                    f"Relative MAE={relative_mae:.6%}"
                )

    output_dir = ROOT / "artifacts" / "xai_batch"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "ig_convergence_results.csv"

    pd.DataFrame(all_results).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========================================")
    print("IG CONVERGENCE TEST COMPLETED")
    print("Saved:", output_path)
    print("========================================")


if __name__ == "__main__":
    main()
